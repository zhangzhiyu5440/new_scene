"""Measure a persistent segmentation worker on saved RGB frames."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from isaaclab_pipeline.grasp_sam_client import SamClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.frames < 1:
        parser.error("--warmup and --frames must be at least one")
    for path in args.images:
        if not path.is_file():
            parser.error(f"image does not exist: {path}")
    started = time.perf_counter()
    client = SamClient()
    startup_ms = (time.perf_counter() - started) * 1000
    rows = []
    try:
        for i in range(1 + args.warmup + args.frames):
            path = args.images[i % len(args.images)]
            masks, timing = client.segment(dict(id=f"frame_{i}", rgb=path))
            rows.append(dict(frame=i, image=str(path), instances=len(masks["masks"]),
                             **{key.removesuffix("_s") + "_ms": value * 1000
                                for key, value in timing.items() if key.endswith("_s")}))
    finally:
        client.close()
    warm = rows[1 + args.warmup:]
    stats = {
        key: {name: round(float(np.percentile([row[key] for row in warm], q)), 3)
              for name, q in (("p50", 50), ("p95", 95), ("max", 100))}
        for key in warm[0] if key.endswith("_ms")
    }
    report = dict(worker=client.ready, startup_ms=round(startup_ms, 3), first_frame=rows[0],
                  warmup_frames=args.warmup, measured_frames=args.frames,
                  warm_stats_ms=stats, frames=warm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, indent=2))


if __name__ == "__main__":
    main()
