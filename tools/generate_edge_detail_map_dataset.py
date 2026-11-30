#!/usr/bin/env python3
"""Generate one edge/detail map array for every packed Bayer GT array."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from validate_edge_detail_map import build_maps

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--black-level", type=float, default=0.0)
    parser.add_argument("--white-level", type=float, default=4095.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()

def init_worker():
    cv2.setNumThreads(1)

def generate_one(task):
    source, destination, black_level, white_level, overwrite = task
    source = Path(source)
    destination = Path(destination)
    if destination.exists() and not overwrite:
        try:
            existing = np.load(destination, mmap_mode="r")
            if existing.shape[0] == 2 and existing.dtype == np.float16:
                return source.name, "skipped", tuple(existing.shape)
        except (OSError, ValueError):
            pass

    raw = np.load(source)
    _, edge, detail, _ = build_maps(raw, black_level, white_level)
    maps = np.stack([edge, detail], axis=0).astype(np.float16)
    temporary = destination.with_suffix(".tmp.npy")
    np.save(temporary, maps)
    temporary.replace(destination)
    return source.name, "generated", tuple(maps.shape)

def main():
    args = parse_args()
    sources = sorted(args.input_dir.glob("*.npy"))
    if not sources:
        raise RuntimeError(f"No .npy files found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            str(source),
            str(args.output_dir / source.name),
            args.black_level,
            args.white_level,
            args.overwrite,
        )
        for source in sources
    ]

    generated = 0
    skipped = 0
    failed = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker
    ) as executor:
        futures = {executor.submit(generate_one, task): task[0] for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            try:
                _, status, _ = future.result()
                generated += status == "generated"
                skipped += status == "skipped"
            except Exception as error:
                failed.append({"source": futures[future], "error": repr(error)})
            if completed == 1 or completed % 25 == 0 or completed == len(futures):
                print(
                    f"[{completed}/{len(futures)}] generated={generated} "
                    f"skipped={skipped} failed={len(failed)}",
                    flush=True,
                )

    manifest = {
        "source_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "source_count": len(sources),
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
        "black_level": args.black_level,
        "white_level": args.white_level,
        "dtype": "float16",
        "shape": [2, "H", "W"],
        "channels": ["edge", "detail"],
    }
    with (args.output_dir / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)

    if failed:
        raise RuntimeError(f"Failed to generate {len(failed)} map files")

if __name__ == "__main__":
    main()
