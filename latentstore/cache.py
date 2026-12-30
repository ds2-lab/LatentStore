"""Per-node cache policy extracted from the serving implementation.

Entries hold immutable bytes. The budget covers payloads only.
"""

from collections import OrderedDict
from math import isfinite

from .tuning import next_alpha

# Sentinel: marks an entry whose promotion is in-progress (normal path).
_NO_PROMOTE = 1 << 60


class ByteCache:
    """Per-node hybrid image + compressed-latent cache with adaptive alpha."""

    def __init__(
        self,
        capacity_bytes: int,
        mode: str = "hybrid",
        alpha: float = 0.4,
        tail_frac: float = 0.01,
        step_frac: float = 0.005,
        window_size: int = 10_000,
        promote_thresh: int = 8,
        T_d: float = 40.0,
        T_m: float = 200.0,
        alpha_min: float = 0.05,
        alpha_max: float = 0.95,
    ):
        if mode not in ("hybrid", "hybrid_fixed", "image_only", "latent_only"):
            raise ValueError("Unknown cache mode")
        if capacity_bytes < 1 or window_size < 1 or promote_thresh < 1:
            raise ValueError("Capacity, window and promotion threshold must be positive")
        if not 0 <= tail_frac <= 1 or not 0 < step_frac <= 1:
            raise ValueError("Invalid tail or step fraction")
        if mode == "hybrid" and not 0 <= alpha_min <= alpha <= alpha_max <= 1:
            raise ValueError("Expected 0 <= alpha_min <= alpha <= alpha_max <= 1")
        if mode == "hybrid_fixed" and not 0 <= alpha <= 1:
            raise ValueError("Expected 0 <= alpha <= 1")
        self._capacity = capacity_bytes
        self._mode = mode
        self._tail_frac = tail_frac
        self._step_frac = step_frac
        self._window_size = window_size

        if mode == "latent_only":
            alpha = 0.0
            promote_thresh = _NO_PROMOTE
            self._alpha_min = 0.0
            self._alpha_max = 0.0
        elif mode == "image_only":
            alpha = 1.0
            self._alpha_min = 1.0
            self._alpha_max = 1.0
        else:
            self._alpha_min = alpha_min
            self._alpha_max = alpha_max

        self._alpha = alpha
        self._promote_thresh = promote_thresh
        self._auto_tune = (mode == "hybrid")

        # Image tier: (PNG bytes, size_bytes)
        self._img_main: OrderedDict[str, tuple[bytes, int]] = OrderedDict()
        self._img_tail: OrderedDict[str, tuple[bytes, int]] = OrderedDict()
        self._img_main_bytes = 0
        self._img_tail_bytes = 0

        # Latent tier: (compressed bytes, size_bytes, hit_count)
        self._lat_main: OrderedDict[str, tuple[bytes, int, int]] = OrderedDict()
        self._lat_tail: OrderedDict[str, tuple[bytes, int, int]] = OrderedDict()
        self._lat_main_bytes = 0
        self._lat_tail_bytes = 0

        self._recompute_caps()

        # Window counters for gradient
        self._w_total = 0
        self._w_img_hit_tail = 0
        self._w_img_miss = 0
        self._w_lat_hit_tail = 0
        self._w_full_miss = 0

        # Cumulative counters
        self._c_img_hit = 0
        self._c_lat_hit = 0
        self._c_full_miss = 0

        self._cost_ema_alpha = 0.05
        self._cost_T_d_ema = T_d
        self._cost_T_m_ema = T_m
        self._cost_T_d_count = 0
        self._cost_T_m_count = 0

    def _recompute_caps(self):
        self._img_cap = int(self._alpha * self._capacity)
        self._lat_cap = self._capacity - self._img_cap
        img_tail = int(self._img_cap * self._tail_frac)
        self._img_tail_cap = img_tail if self._auto_tune else 0
        self._img_main_cap = self._img_cap - self._img_tail_cap
        lat_tail = int(self._lat_cap * self._tail_frac)
        self._lat_tail_cap = lat_tail if self._auto_tune else 0
        self._lat_main_cap = self._lat_cap - self._lat_tail_cap

    def _effective_image_only(self) -> bool:
        """Whether current capacity config is equivalent to image-only."""
        return self._img_cap > 0 and self._lat_cap == 0

    # ── Internal LRU helpers ──

    def _img_overflow_main_to_tail(self):
        while self._img_main_bytes > self._img_main_cap and self._img_main:
            k, (ref, sz) = self._img_main.popitem(last=False)
            self._img_main_bytes -= sz
            if self._img_tail_cap > 0:
                self._img_tail[k] = (ref, sz)
                self._img_tail_bytes += sz
        self._img_evict_tail()

    def _img_evict_tail(self):
        while self._img_tail_bytes > self._img_tail_cap and self._img_tail:
            _, (_, sz) = self._img_tail.popitem(last=False)
            self._img_tail_bytes -= sz

    def _lat_overflow_main_to_tail(self):
        while self._lat_main_bytes > self._lat_main_cap and self._lat_main:
            k, (ref, sz, cnt) = self._lat_main.popitem(last=False)
            self._lat_main_bytes -= sz
            if self._lat_tail_cap > 0:
                self._lat_tail[k] = (ref, sz, cnt)
                self._lat_tail_bytes += sz
        self._lat_evict_tail()

    def _lat_evict_tail(self):
        while self._lat_tail_bytes > self._lat_tail_cap and self._lat_tail:
            _, (_, sz, _) = self._lat_tail.popitem(last=False)
            self._lat_tail_bytes -= sz

    def _remove_from_latent(self, key: str):
        if key in self._lat_main:
            _, sz, _ = self._lat_main.pop(key)
            self._lat_main_bytes -= sz
        elif key in self._lat_tail:
            _, sz, _ = self._lat_tail.pop(key)
            self._lat_tail_bytes -= sz

    # ── Shared accounting ──

    def lookup(self, key: str, *, allow_promotion: bool = True) -> tuple[bytes | None, str, bool]:
        """Return payload, hit class and whether to store the decoded image.

        A coalesced request updates the LRU and counts, but defers promotion
        until a subsequent decode. A failed promotion must call reset_promote.
        """
        self._w_total += 1

        # Image tier
        if key in self._img_main:
            self._img_main.move_to_end(key)
            self._c_img_hit += 1
            ref, _ = self._img_main[key]
            self._maybe_step_window()
            return ref, "image_hit", False

        if key in self._img_tail:
            ref, sz = self._img_tail.pop(key)
            self._img_tail_bytes -= sz
            self._img_main[key] = (ref, sz)
            self._img_main_bytes += sz
            self._img_overflow_main_to_tail()
            self._w_img_hit_tail += 1
            self._c_img_hit += 1
            self._maybe_step_window()
            return ref, "image_hit", False

        self._w_img_miss += 1

        # Latent tier
        if key in self._lat_main:
            ref, sz, cnt = self._lat_main[key]
            should_promote = False
            if cnt < _NO_PROMOTE:
                cnt += 1
                if (allow_promotion and cnt >= self._promote_thresh
                        and self._img_cap > 0):
                    should_promote = True
                    cnt = _NO_PROMOTE
            self._lat_main[key] = (ref, sz, cnt)
            self._lat_main.move_to_end(key)
            self._c_lat_hit += 1
            self._maybe_step_window()
            return ref, "latent_hit", should_promote

        if key in self._lat_tail:
            ref, sz, cnt = self._lat_tail.pop(key)
            self._lat_tail_bytes -= sz
            should_promote = False
            if cnt < _NO_PROMOTE:
                cnt += 1
                if (allow_promotion and cnt >= self._promote_thresh
                        and self._img_cap > 0):
                    should_promote = True
                    cnt = _NO_PROMOTE
            self._lat_main[key] = (ref, sz, cnt)
            self._lat_main_bytes += sz
            self._lat_overflow_main_to_tail()
            self._w_lat_hit_tail += 1
            self._c_lat_hit += 1
            self._maybe_step_window()
            return ref, "latent_hit", should_promote

        # Full miss
        self._w_full_miss += 1
        self._c_full_miss += 1
        self._maybe_step_window()
        sp = self._effective_image_only() if allow_promotion else False
        return None, "miss", sp

    def put_latent(self, key: str, data: bytes) -> bool:
        """Admit compressed bytes on a miss. Preserve any existing image."""
        size_bytes = len(data)
        if not 0 < size_bytes <= max(self._lat_main_cap, self._lat_tail_cap):
            return False
        if key in self._img_main or key in self._img_tail:
            return False
        self._remove_from_latent(key)

        while (self._lat_main_bytes + self._lat_tail_bytes + size_bytes
               > self._lat_cap and (self._lat_tail or self._lat_main)):
            if self._lat_tail:
                _, (_, sz, _) = self._lat_tail.popitem(last=False)
                self._lat_tail_bytes -= sz
            elif self._lat_main:
                _, (_, sz, _) = self._lat_main.popitem(last=False)
                self._lat_main_bytes -= sz

        self._lat_main[key] = (data, size_bytes, 0)
        self._lat_main_bytes += size_bytes
        self._lat_overflow_main_to_tail()
        return True

    def put_image(self, key: str, data: bytes) -> bool:
        """Promote exclusively. Reject oversized images before removing a latent."""
        size_bytes = len(data)
        if not 0 < size_bytes <= max(self._img_main_cap, self._img_tail_cap):
            return False
        self._remove_from_latent(key)

        if key in self._img_main:
            _, old_sz = self._img_main.pop(key)
            self._img_main_bytes -= old_sz
        elif key in self._img_tail:
            _, old_sz = self._img_tail.pop(key)
            self._img_tail_bytes -= old_sz

        while (self._img_main_bytes + self._img_tail_bytes + size_bytes
               > self._img_cap and (self._img_tail or self._img_main)):
            if self._img_tail:
                _, (_, sz) = self._img_tail.popitem(last=False)
                self._img_tail_bytes -= sz
            elif self._img_main:
                _, (_, sz) = self._img_main.popitem(last=False)
                self._img_main_bytes -= sz

        self._img_main[key] = (data, size_bytes)
        self._img_main_bytes += size_bytes
        self._img_overflow_main_to_tail()
        return True

    def reset_promote(self, key: str) -> None:
        """Undo _NO_PROMOTE on normal-path promotion failure."""
        for d in (self._lat_main, self._lat_tail):
            if key in d:
                ref, sz, cnt = d[key]
                if cnt >= _NO_PROMOTE:
                    d[key] = (ref, sz, self._promote_thresh - 1)
                return

    def has_latent(self, key: str) -> bool:
        """Check residency without recording another access during spillover."""
        return key in self._lat_main or key in self._lat_tail

    def _maybe_step_window(self):
        if not self._auto_tune or self._w_total < self._window_size:
            return
        self._alpha = next_alpha(
            self._alpha, self._step_frac, self._alpha_min, self._alpha_max,
            requests=self._w_total, image_misses=self._w_img_miss,
            full_misses=self._w_full_miss, image_tail_hits=self._w_img_hit_tail,
            latent_tail_hits=self._w_lat_hit_tail,
            T_d=self._cost_T_d_ema, T_m=self._cost_T_m_ema,
        )
        self._recompute_caps()
        self._img_overflow_main_to_tail()
        self._lat_overflow_main_to_tail()

        self._w_total = 0
        self._w_img_hit_tail = 0
        self._w_img_miss = 0
        self._w_lat_hit_tail = 0
        self._w_full_miss = 0

    # ── Cost EMA ──

    def update_cost(self, hit_type: str, gpu_total_ms: float):
        """Update EMA of T_d (latent_hit cost) and T_m (miss cost) from real measurements."""
        if gpu_total_ms <= 0 or not isfinite(gpu_total_ms):
            return
        a = self._cost_ema_alpha
        if hit_type == "latent_hit":
            self._cost_T_d_count += 1
            if self._cost_T_d_count <= 10:
                self._cost_T_d_ema = (
                    self._cost_T_d_ema * (self._cost_T_d_count - 1) + gpu_total_ms
                ) / self._cost_T_d_count
            else:
                self._cost_T_d_ema += a * (gpu_total_ms - self._cost_T_d_ema)
        elif hit_type == "miss":
            self._cost_T_m_count += 1
            if self._cost_T_m_count <= 10:
                self._cost_T_m_ema = (
                    self._cost_T_m_ema * (self._cost_T_m_count - 1) + gpu_total_ms
                ) / self._cost_T_m_count
            else:
                self._cost_T_m_ema += a * (gpu_total_ms - self._cost_T_m_ema)

    # ── Stats ──

    def stats(self) -> dict:
        total = self._c_img_hit + self._c_lat_hit + self._c_full_miss
        img_entries = len(self._img_main) + len(self._img_tail)
        lat_entries = len(self._lat_main) + len(self._lat_tail)
        img_bytes = self._img_main_bytes + self._img_tail_bytes
        lat_bytes = self._lat_main_bytes + self._lat_tail_bytes
        return {
            "mode": self._mode,
            "alpha": round(self._alpha, 4),
            "img_entries": img_entries,
            "img_bytes": img_bytes,
            "img_cap_bytes": self._img_cap,
            "lat_entries": lat_entries,
            "lat_bytes": lat_bytes,
            "lat_cap_bytes": self._lat_cap,
            "capacity_bytes": self._capacity,
            "utilization": (img_bytes + lat_bytes) / self._capacity if self._capacity > 0 else 0.0,
            "image_hits": self._c_img_hit,
            "latent_hits": self._c_lat_hit,
            "full_misses": self._c_full_miss,
            "hit_rate": (self._c_img_hit + self._c_lat_hit) / total if total > 0 else 0.0,
            "promote_thresh": self._promote_thresh if self._promote_thresh < _NO_PROMOTE else None,
            "T_d_ema": round(self._cost_T_d_ema, 1),
            "T_m_ema": round(self._cost_T_m_ema, 1),
        }
