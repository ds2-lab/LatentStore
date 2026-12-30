"""Trace simulator with fixed per-format costs and optional online tuning."""

from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .tuning import next_alpha

HitClass = Literal["image_hit", "latent_hit", "miss"]


def _overflow(main: OrderedDict, tail: OrderedDict, mc: int, tc: int) -> None:
    if len(main) > mc:
        k, v = main.popitem(last=False)
        if tc > 0:
            tail[k] = v
            if len(tail) > tc:
                tail.popitem(last=False)


def _resize_pair(main: OrderedDict, tail: OrderedDict, mc: int, tc: int) -> None:
    while len(main) > mc and main:
        k, v = main.popitem(last=False)
        if tc > 0:
            tail[k] = v
    while len(tail) > tc and tail:
        tail.popitem(last=False)


def _caps_from_alpha(
    alpha: float,
    node_cap: float,
    avg_img: float,
    avg_lat: float,
    ti_img: int,
    ti_lat: int,
) -> tuple[int, int, int, int, int, int]:
    n_i = max(0, int(alpha * node_cap / avg_img))
    n_l = max(1, int((1 - alpha) * node_cap / avg_lat))
    tc_i = min(ti_img, n_i) if n_i > 0 else 0
    mc_i = max(0, n_i - tc_i)
    tc_l = min(ti_lat, n_l)
    mc_l = max(0, n_l - tc_l)
    return n_i, n_l, mc_i, tc_i, mc_l, tc_l


@dataclass
class CacheStats:
    image_hits: int = 0
    latent_hits: int = 0
    misses: int = 0


class HybridCache:
    """Count-based LRU model. An image costs five units and a latent one by default.

    Each tail targets tail_frac of the total budget, capped by its tier size.
    Call pop_window_stats() after each full window to apply the tuning rule.
    """

    def __init__(
        self,
        node_cap: float,
        avg_img: float = 5.0,
        avg_lat: float = 1.0,
        T_d: float = 40.0,
        T_m: float = 180.0,
        alpha0: float = 0.5,
        step_frac: float = 0.005,
        window: int = 10_000,
        tail_frac: float = 0.04,
        promote_thresh: int = 8,
        alpha_min: float = 0.05,
        alpha_max: float = 0.95,
        static: bool = False,
    ) -> None:
        if not all(isfinite(x) and x > 0 for x in (node_cap, avg_img, avg_lat)):
            raise ValueError("Cache and object sizes must be positive and finite")
        if not 0 < alpha_min <= alpha0 <= alpha_max < 1:
            raise ValueError("Expected 0 < alpha_min <= alpha0 <= alpha_max < 1")
        if not 0 < tail_frac <= 1 or not 0 < step_frac <= 1:
            raise ValueError("Tail and step fractions must be in (0, 1]")
        if window < 1 or promote_thresh < 1:
            raise ValueError("Window and promotion threshold must be positive")
        self.node_cap = node_cap
        self.avg_img = avg_img
        self.avg_lat = avg_lat
        self.T_d = T_d
        self.T_m = T_m
        self.alpha = alpha0
        self.step = step_frac
        self.window = window
        self.tail_frac = tail_frac
        self.promote_thresh = promote_thresh
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.static = static

        tail_units = tail_frac * node_cap
        self.ti_img = max(1, int(tail_units / avg_img))
        self.ti_lat = max(1, int(tail_units / avg_lat))

        (self.n_i, self.n_l,
         self.imc, self.itc, self.lmc, self.ltc) = _caps_from_alpha(
            self.alpha, node_cap, avg_img, avg_lat, self.ti_img, self.ti_lat,
        )

        self.img_m: OrderedDict = OrderedDict()
        self.img_t: OrderedDict = OrderedDict()
        self.lat_m: OrderedDict = OrderedDict()
        self.lat_t: OrderedDict = OrderedDict()

        # Window counters (for tuner gradient + per-window E[T]).
        self.wt = 0
        self.w_ihm = 0  # image-main hit
        self.w_iht = 0  # image-tail hit
        self.w_im = 0   # request not in image tier (image miss)
        self.w_lhm = 0  # latent-main hit
        self.w_lht = 0  # latent-tail hit
        self.w_fm = 0   # full miss

        # Cumulative stats.
        self.stats = CacheStats()

    def access(self, key) -> HitClass:
        self.wt += 1
        if key in self.img_m:
            self.img_m.move_to_end(key)
            self.w_ihm += 1
            self.stats.image_hits += 1
            result = "image_hit"
        elif key in self.img_t:
            del self.img_t[key]
            self.img_m[key] = None
            _overflow(self.img_m, self.img_t, self.imc, self.itc)
            self.w_iht += 1
            self.stats.image_hits += 1
            result = "image_hit"
        else:
            self.w_im += 1
            if key in self.lat_m:
                cnt = self.lat_m[key] + 1
                self.w_lhm += 1
                self.stats.latent_hits += 1
                if cnt >= self.promote_thresh:
                    del self.lat_m[key]
                    self.img_m[key] = None
                    _overflow(self.img_m, self.img_t, self.imc, self.itc)
                else:
                    self.lat_m[key] = cnt
                    self.lat_m.move_to_end(key)
                result = "latent_hit"
            elif key in self.lat_t:
                cnt = self.lat_t[key] + 1
                del self.lat_t[key]
                self.w_lht += 1
                self.stats.latent_hits += 1
                if cnt >= self.promote_thresh:
                    self.img_m[key] = None
                    _overflow(self.img_m, self.img_t, self.imc, self.itc)
                else:
                    self.lat_m[key] = cnt
                    _overflow(self.lat_m, self.lat_t, self.lmc, self.ltc)
                result = "latent_hit"
            else:
                self.w_fm += 1
                self.stats.misses += 1
                self.lat_m[key] = 0
                _overflow(self.lat_m, self.lat_t, self.lmc, self.ltc)
                result = "miss"

        return result

    def window_full(self) -> bool:
        return self.wt >= self.window

    def pop_window_stats(self) -> dict:
        """Return the current window's hit/miss breakdown and reset counters.

        Also runs one tuner step (unless static=True). Caller must invoke this
        whenever `window_full()` is True.
        """
        wt = self.wt
        ihm, iht = self.w_ihm, self.w_iht
        lhm, lht = self.w_lhm, self.w_lht
        im, fm = self.w_im, self.w_fm
        alpha_before = self.alpha

        # E[T] for this window: image-hit cost = 0, latent hit = T_d, miss = T_m.
        if wt:
            wET = (self.T_d * (lhm + lht) + self.T_m * fm) / wt
        else:
            wET = float("nan")

        # Tuner step.
        if not self.static and wt > 0:
            new_alpha = next_alpha(
                self.alpha, self.step, self.alpha_min, self.alpha_max,
                requests=wt, image_misses=im, full_misses=fm,
                image_tail_hits=iht, latent_tail_hits=lht,
                T_d=self.T_d, T_m=self.T_m,
            )
            if new_alpha != self.alpha:
                self.alpha = new_alpha
                (self.n_i, self.n_l,
                 self.imc, self.itc, self.lmc, self.ltc) = _caps_from_alpha(
                    self.alpha, self.node_cap, self.avg_img, self.avg_lat,
                    self.ti_img, self.ti_lat,
                )
                _resize_pair(self.img_m, self.img_t, self.imc, self.itc)
                _resize_pair(self.lat_m, self.lat_t, self.lmc, self.ltc)

        out = {
            "n_req": wt,
            "image_hits": ihm + iht,
            "latent_hits": lhm + lht,
            "misses": fm,
            "image_tail_hits": iht,
            "latent_tail_hits": lht,
            "ET_ms": wET,
            "alpha_before": alpha_before,
            "alpha_after": self.alpha,
        }

        # Reset window.
        self.wt = self.w_ihm = self.w_iht = self.w_im = 0
        self.w_lhm = self.w_lht = self.w_fm = 0
        return out
