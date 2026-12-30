"""Stream requests through the fixed-size trace simulator."""

import argparse
import csv
import json
import random
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

from latentstore import HybridCache


def synthetic() -> Iterator[str]:
    """Generate a deterministic workload with shifting popularity."""
    rng = random.Random(17)
    for hot_set in (50, 500, 80, 250):
        for _ in range(25_000):
            population = hot_set if rng.random() < 0.85 else 2000
            yield f"item-{rng.randrange(population)}"


def read_keys(path: Path) -> Iterator[str]:
    """Stream a CSV with an image_id column or a whitespace replay file."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".csv":
            rows = csv.DictReader(f)
            if "image_id" not in (rows.fieldnames or []):
                raise ValueError("CSV requires an image_id column")
            for row in rows:
                key = (row.get("image_id") or "").strip()
                if not key:
                    raise ValueError(f"Empty image_id at CSV line {rows.line_num}")
                yield key
        else:
            for number, line in enumerate(f, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) not in (2, 3):
                    raise ValueError(f"Expected timestamp, ID and optional size at line {number}")
                yield fields[1]


def replay(cache: HybridCache, keys: Iterable[str]) -> dict:
    initial = cache.alpha
    for key in keys:
        cache.access(key)
        if cache.window_full():
            cache.pop_window_stats()

    stats = cache.stats
    total = stats.image_hits + stats.latent_hits + stats.misses
    if not total:
        raise ValueError("Empty request stream")
    cost = cache.T_d * stats.latent_hits + cache.T_m * stats.misses
    return {
        "requests": total,
        "image_hits": stats.image_hits,
        "latent_hits": stats.latent_hits,
        "misses": stats.misses,
        "mean_modeled_ms": round(cost / total, 4),
        "initial_alpha": initial,
        "final_alpha": round(cache.alpha, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--trace", type=Path, help="CSV or text trace, defaults to synthetic data")
    parser.add_argument("--limit", type=int, help="Maximum number of requests")
    parser.add_argument("--cache-units", type=float, default=1000, help="Total budget in latent units")
    parser.add_argument("--alpha", type=float, default=0.5, help="Initial image fraction")
    parser.add_argument("--static", action="store_true", help="Keep alpha fixed")
    parser.add_argument("--window", type=int, default=1000, help="Requests per tuning window")
    parser.add_argument("--step", type=float, default=0.005, help="Alpha step size")
    parser.add_argument("--tau", type=float, default=0.10, help="Tail fraction of total capacity")
    parser.add_argument("--promote-h", type=int, default=8, help="Latent hits before promotion")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        cache = HybridCache(
            node_cap=args.cache_units, alpha0=args.alpha, static=args.static,
            window=args.window, step_frac=args.step, tail_frac=args.tau,
            promote_thresh=args.promote_h,
        )
        keys = read_keys(args.trace) if args.trace else synthetic()
        result = replay(cache, islice(keys, args.limit))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
