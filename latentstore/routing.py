"""Single-event-loop adaptation of the owner and spillover routing policy."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from .cache import ByteCache


@dataclass(frozen=True)
class Decoded:
    image: bytes
    latent: bytes
    elapsed_ms: float


# A worker receives its index, the object ID and the owner's latent, if present.
Decode = Callable[[int, str, bytes | None], Awaitable[Decoded]]


class Router:
    """Coalesce duplicate reads and keep every cache update on the owner."""

    def __init__(
        self, caches: Sequence[ByteCache], workers_per_node: Sequence[int],
        decode: Decode, overflow_threshold: int = 8,
    ):
        if not caches or len(caches) != len(workers_per_node):
            raise ValueError("Each node needs a cache and a worker count")
        if overflow_threshold < 0 or any(n < 1 for n in workers_per_node):
            raise ValueError("Invalid threshold or worker count")
        self.caches = tuple(caches)
        self.decode = decode
        self.threshold = overflow_threshold
        self._workers = []
        self._in_flight = []
        for n in workers_per_node:
            first = len(self._in_flight)
            self._workers.append(range(first, first + n))
            self._in_flight.extend([0] * n)
        self._pending: dict[str, asyncio.Task[bytes]] = {}

    def owner(self, key: str) -> int:
        """Match the fixed cluster's hash-modulo placement."""
        digest = hashlib.md5(key.encode(), usedforsecurity=False).digest()
        return int.from_bytes(digest, "big") % len(self.caches)

    async def read(self, key: str) -> bytes:
        owner = self.owner(key)
        task = self._pending.get(key)
        if task is not None:
            result = await asyncio.shield(task)
            self.caches[owner].lookup(key, allow_promotion=False)
            return result

        task = asyncio.create_task(self._dispatch(key, owner))
        self._pending[key] = task

        def finished(done: asyncio.Task) -> None:
            self._pending.pop(key, None)
            if not done.cancelled():
                done.exception()  # The last waiter may have been cancelled.

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _dispatch(self, key: str, owner: int) -> bytes:
        cache = self.caches[owner]
        worker = min(self._workers[owner], key=self._in_flight.__getitem__)
        overflow = self._in_flight[worker] > self.threshold

        payload, hit, promote = cache.lookup(key)
        if hit == "image_hit":
            return payload
        if overflow:
            worker = min(range(len(self._in_flight)), key=self._in_flight.__getitem__)

        self._in_flight[worker] += 1
        try:
            result = await self.decode(worker, key, payload)
            cache.update_cost(hit, result.elapsed_ms)
            if promote:
                # A spillover decode may outlive the owner's latent entry.
                if not overflow or hit == "miss" or cache.has_latent(key):
                    if not cache.put_image(key, result.image):
                        cache.reset_promote(key)
            elif hit == "miss":
                cache.put_latent(key, result.latent)
            return result.image
        except (Exception, asyncio.CancelledError):
            if promote:
                cache.reset_promote(key)
            raise
        finally:
            self._in_flight[worker] -= 1
