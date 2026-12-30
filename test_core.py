"""Deterministic checks for the standalone algorithms."""

import asyncio
import tempfile
import unittest
from pathlib import Path

from latentstore import ByteCache, Decoded, HybridCache, Router
from latentstore.tuning import next_alpha
from replay import read_keys, replay


class SimulationTests(unittest.TestCase):
    def test_promoting_request_is_a_latent_hit(self):
        cache = HybridCache(100, promote_thresh=2)
        self.assertEqual([cache.access("x") for _ in range(4)],
                         ["miss", "latent_hit", "latent_hit", "image_hit"])
        self.assertEqual(cache.pop_window_stats()["ET_ms"], 65.0)

    def test_tail_direction_and_bounds(self):
        def step(i, l):
            return next_alpha(
                0.5, 0.1, 0.45, 0.55, requests=30, image_misses=20, full_misses=5,
                image_tail_hits=i, latent_tail_hits=l, T_d=40, T_m=180,
            )

        self.assertEqual(step(1, 0), 0.55)
        self.assertEqual(step(0, 1), 0.45)
        self.assertEqual(step(0, 0), 0.5)

    def test_latent_tail_and_partial_window(self):
        # With 20 units, 10 latents fit. The oldest two occupy the tail.
        for static in (True, False):
            cache = HybridCache(20, window=11, tail_frac=0.1, static=static)
            result = replay(cache, [*range(10), 0, 1])
            self.assertEqual(result["final_alpha"], 0.5 if static else 0.495)
            self.assertEqual(result["latent_hits"], 2)
            self.assertEqual(cache.wt, 1)

    def test_formats(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "input.csv"
            text_path = Path(d) / "input.txt"
            csv_path.write_text("timestamp,image_id,model_id\n1,001,a\n2,002,b\n")
            text_path.write_text("1 001 80\n2 002 70\n")
            for path in (csv_path, text_path):
                self.assertEqual(list(read_keys(path)), ["001", "002"])


class ByteCacheTests(unittest.TestCase):
    def test_failed_promotion_keeps_latent(self):
        cache = ByteCache(100, alpha=0.5, promote_thresh=1, tail_frac=0.1)
        self.assertTrue(cache.put_latent("a", b"x"))
        self.assertEqual(cache.lookup("a"), (b"x", "latent_hit", True))
        self.assertFalse(cache.put_image("a", bytes(48)))
        cache.reset_promote("a")
        self.assertTrue(cache.lookup("a")[2])
        self.assertTrue(cache.put_image("a", bytes(40)))
        self.assertFalse(cache.has_latent("a"))
        self.assertFalse(cache.put_latent("a", b"y"))

    def test_image_tail_grows_image_budget(self):
        cache = ByteCache(100, alpha=0.5, tail_frac=0.2, window_size=1, step_frac=0.1)
        for key in "abcde":
            cache.put_image(key, bytes(10))
        self.assertEqual(cache.lookup("a")[1], "image_hit")
        self.assertEqual(cache.stats()["img_cap_bytes"], 60)

    def test_lru_bytes_and_costs(self):
        cache = ByteCache(10, mode="latent_only")
        for key in "abac":
            if cache.lookup(key)[1] == "miss":
                cache.put_latent(key, bytes(5))
        self.assertTrue(cache.has_latent("a"))
        self.assertFalse(cache.has_latent("b"))
        self.assertEqual(cache.stats()["lat_bytes"], 10)
        for _ in range(10):
            cache.update_cost("miss", 100)
        cache.update_cost("miss", 120)
        self.assertEqual(cache.stats()["T_m_ema"], 101)


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_coalescing_and_promotion(self):
        calls = []

        async def decode(worker, key, latent):
            calls.append(latent)
            return Decoded(b"image", b"z", 30)

        cache = ByteCache(100, promote_thresh=2)
        router = Router([cache], [1], decode)
        images = await asyncio.gather(router.read("a"), router.read("a"))
        self.assertEqual(images, [b"image", b"image"])
        await router.read("a")
        await router.read("a")
        self.assertEqual(calls, [None, b"z"])
        self.assertEqual(cache.stats()["latent_hits"], 2)
        self.assertEqual(cache.stats()["image_hits"], 1)

    async def test_spillover_pins_cache(self):
        release, started = asyncio.Event(), asyncio.Event()
        workers = []

        async def decode(worker, key, latent):
            workers.append(worker)
            if len(workers) == 1:
                started.set()
                await release.wait()
            return Decoded(b"image", b"z", 30)

        caches = [ByteCache(100) for _ in range(2)]
        router = Router(caches, [1, 1], decode, overflow_threshold=0)
        a, b = [str(i) for i in range(20) if router.owner(str(i)) == 0][:2]
        first = asyncio.create_task(router.read(a))
        await asyncio.wait_for(started.wait(), timeout=2)
        await router.read(b)
        release.set()
        await first
        self.assertEqual(workers, [0, 1])
        self.assertTrue(caches[0].has_latent(b))
        self.assertFalse(caches[1].has_latent(b))

    async def test_decode_failure_retries_promotion(self):
        calls = []

        async def decode(worker, key, latent):
            calls.append(latent)
            if len(calls) == 1:
                raise RuntimeError("decode failed")
            return Decoded(b"image", b"z", 30)

        cache = ByteCache(100, promote_thresh=1)
        cache.put_latent("a", b"z")
        router = Router([cache], [1], decode)
        with self.assertRaises(RuntimeError):
            await router.read("a")
        await router.read("a")
        self.assertEqual(cache.lookup("a")[1], "image_hit")


if __name__ == "__main__":
    unittest.main()
