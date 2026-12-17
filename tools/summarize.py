"""Recompute the published session summary from the redacted frame timings."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def summary(rec):
    n = rec["samples"]
    host, display = rec["session_model_ms"], rec["session_display_ms"]
    if not isinstance(n, int) or n < 1 or len(host) != n or len(display) != n:
        raise ValueError("Inconsistent frame count")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in host + display):
        raise ValueError("Invalid timings")
    if any(d + 0.6 < h for d, h in zip(display, host)):
        raise ValueError("Display time is shorter than model time")
    def percentile(arr, p):
        return sorted(arr)[math.ceil(len(arr) * p) - 1]
    remainder = [d - h for h, d in zip(host, display)]
    return dict(samples=n, reported_fps=rec.get("processed_fps"), median_ms=percentile(display,.5),
                p95_ms=percentile(display,.95), model_median_ms=percentile(host,.5),
                model_p95_ms=percentile(host,.95), other_median_ms=round(percentile(remainder,.5),2),
                at_most_100_ms=sum(d <= 100 for d in display),
                over_200_ms=sum(d > 200 for d in display))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", nargs="?", type=Path, default=ROOT/"metrics/iphone.json")
    args = cli.parse_args()
    print(json.dumps(summary(json.loads(args.path.read_text("utf8"))), indent=2))
