#!/usr/bin/env python3
"""Create one inspection PNG for every edge/detail map array."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from validate_edge_detail_map import add_title, colorize, raw_preview

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--map-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--black-level", type=float, default=0.0)
    parser.add_argument("--white-level", type=float, default=4095.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()

def init_worker():
    cv2.setNumThreads(1)

def generate_one(task):
    source_path, map_path, output_path, black_level, white_level, overwrite = task
    source_path = Path(source_path)
    map_path = Path(map_path)
    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        existing = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
        if existing is not None and existing.size > 0:
            return output_path.name, "skipped", tuple(existing.shape)

    raw = np.load(source_path)
    maps = np.load(map_path)
    if maps.ndim != 3 or maps.shape[0] != 2:
        raise ValueError(f"Expected [2, H, W] map at {map_path}, got {maps.shape}")
    if raw.shape[-2:] != maps.shape[-2:]:
        raise ValueError(
            f"Spatial mismatch for {source_path.name}: raw={raw.shape}, map={maps.shape}"
        )

    linear = np.clip(
        (raw.astype(np.float32) - black_level) / (white_level - black_level),
        0.0,
        1.0,
    )
    edge = maps[0].astype(np.float32)
    detail = maps[1].astype(np.float32)
    combined = np.maximum(edge, 0.75 * detail)

    source = raw_preview(linear)
    edge_color = colorize(edge)
    detail_color = colorize(detail)
    combined_color = colorize(combined)
    overlay = cv2.addWeighted(source, 0.62, combined_color, 0.38, 0.0)
    panel = np.concatenate(
        [
            add_title(source, "Source preview"),
            add_title(edge_color, "Edge map"),
            add_title(detail_color, "Detail map"),
            add_title(combined_color, "Combined map"),
            add_title(overlay, "Overlay"),
        ],
        axis=1,
    )

    temporary = output_path.with_suffix(".tmp.png")
    if not cv2.imwrite(
        str(temporary), panel, [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ):
        raise OSError(f"Failed to write {temporary}")
    temporary.replace(output_path)
    return output_path.name, "generated", tuple(panel.shape)

def main():
    args = parse_args()
    map_paths = sorted(args.map_dir.glob("*.npy"))
    if not map_paths:
        raise RuntimeError(f"No .npy files found in {args.map_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    missing_sources = []
    for map_path in map_paths:
        source_path = args.source_dir / map_path.name
        if not source_path.exists():
            missing_sources.append(source_path.name)
            continue
        tasks.append(
            (
                str(source_path),
                str(map_path),
                str(args.output_dir / f"{map_path.stem}.png"),
                args.black_level,
                args.white_level,
                args.overwrite,
            )
        )
    if missing_sources:
        raise RuntimeError(f"Missing {len(missing_sources)} source arrays")

    generated = 0
    skipped = 0
    failed = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker
    ) as executor:
        futures = {executor.submit(generate_one, task): task[1] for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            try:
                _, status, _ = future.result()
                generated += status == "generated"
                skipped += status == "skipped"
            except Exception as error:
                failed.append({"map": futures[future], "error": repr(error)})
            if completed == 1 or completed % 25 == 0 or completed == len(futures):
                print(
                    f"[{completed}/{len(futures)}] generated={generated} "
                    f"skipped={skipped} failed={len(failed)}",
                    flush=True,
                )

    manifest = {
        "source_dir": str(args.source_dir),
        "map_dir": str(args.map_dir),
        "output_dir": str(args.output_dir),
        "map_count": len(map_paths),
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
        "layout": ["source", "edge", "detail", "combined", "overlay"],
        "combined_formula": "max(edge, 0.75 * detail)",
    }
    with (args.output_dir / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)

    if failed:
        raise RuntimeError(f"Failed to generate {len(failed)} PNG files")

if __name__ == "__main__":
    main()
