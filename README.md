# LatentStore Core

LatentStore splits a cache between decoded images and compressed latents.
An image hit avoids a decode. A latent hit avoids fetching the latent from
storage. The policy estimates which tier would benefit more from the next
increment of space.

This standalone release contains the caching and request routing algorithms.
It runs on Python 3.10+ with the standard library. The distributed runtime,
model weights, storage backend, traces, and experiment outputs are excluded.

## Quick start

From this directory, run the synthetic workload, hold the cache split fixed
for comparison, and run the tests.

```sh
python3 replay.py
python3 replay.py --static
python3 -m unittest -v
```

The built-in workload generates 100,000 deterministic requests across four
phases with different hot sets. The output reports hit counts, misses, mean
modeled cost, and initial and final image fractions. These numbers describe
the example workload only.

## Algorithm guide

| Module | Role |
| --- | --- |
| [cache.py](latentstore/cache.py) | Per-node byte budgets, exclusive promotion, eviction and measured cost updates |
| [tuning.py](latentstore/tuning.py) | Marginal-hit gradient and bounded update of the image fraction α |
| [simulation.py](latentstore/simulation.py) | Trace simulation with fixed object sizes and static or adaptive partitioning |
| [routing.py](latentstore/routing.py) | Duplicate request coalescing, owner selection and load-based spillover |

On a miss, the hybrid policy admits a latent. After **h** latent hits, it
replaces that latent with the decoded image. The triggering request is still
a latent hit. Each tier maintains an LRU main segment and a cold tail.
Every **W** requests the tuner uses the two tail hit counts to estimate
the effect of reallocating space. A negative gradient increases α, a
positive gradient decreases it, and a zero gradient leaves it unchanged.

The two implementations use different capacity conventions.

| | `HybridCache` simulator | `ByteCache` serving policy |
| --- | --- | --- |
| Accounting | 5 units per image, 1 per latent by default | Actual payload bytes |
| Tail target | Fraction of the total budget, rounded to slots and capped at the tier size | Fraction of each tier in adaptive mode |
| Cost inputs | Fixed latent-hit and miss costs | Running averages for the first 10 samples per class, then exponential smoothing |
| Tuning | Caller invokes `pop_window_stats()` after a full window | Automatic during `lookup()` |

## Replay an external trace

```sh
python3 replay.py --trace requests.csv --limit 100000 --cache-units 10000
python3 replay.py --trace requests.txt --window 10000 --alpha 0.4 --promote-h 8
python3 replay.py --help
```

Supply a CSV with an `image_id` header or a whitespace file containing
`timestamp object_id [image_bytes]` per line. The simulator streams IDs in
file order. It ignores timestamps and byte sizes. The final partial window
counts toward totals without triggering a tuning step.

The driver defaults to 1,000 capacity units and 1,000 requests per window
for the demo. For the full-trace 1% sensitivity configuration, use the
following settings with your own input file.

```sh
python3 replay.py --trace merged.csv --cache-units 4574205 --alpha 0.5 \
    --window 1000000 --step 0.005 --tau 0.10 --promote-h 8
```

The modeled cost is `(40 × latent_hits + 180 × misses) / requests` in
milliseconds, with image hits as the zero-cost reference. It excludes network,
queueing and other end-to-end overhead.

## Run the serving policy locally

The router accepts an asynchronous decode function. Its arguments are the
worker index, object ID, and cached latent bytes if available. This example
uses synthetic payloads and a fixed cost.

```python
import asyncio
from latentstore import ByteCache, Decoded, Router


async def decode(worker, key, latent):
    return Decoded(image=b"example-image", latent=latent or b"z", elapsed_ms=40)


async def main():
    caches = [ByteCache(1024, promote_thresh=2) for _ in range(2)]
    router = Router(caches, [1, 1], decode, overflow_threshold=8)
    await asyncio.gather(router.read("example"), router.read("example"))
    await router.read("example")
    await router.read("example")
    print(caches[router.owner("example")].stats())


asyncio.run(main())
```

The router maps keys to owners by hash modulo node count. With a fixed node
list, a key retains its owner even when another worker decodes it. When the
least busy local worker exceeds the threshold, a decode goes to the globally
least busy worker. Image hits bypass decoding. Concurrent requests for the
same key share one task, and the owner accounts for each completed read.

This version runs on one event loop and stores payloads in memory. It
performs writeback locally and rejects an entry that cannot fit in either
segment before replacing a cached latent. It does not model distributed
transport or GPU latency.

## License

LatentStore Core is available under the [MIT License](LICENSE).
