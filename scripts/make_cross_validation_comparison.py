"""Make horizontal comparisons from completed fixed-validation PNGs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ANALYSIS_ROOT = Path(
    "/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/analysis")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="comparison output directory")
    parser.add_argument("--sample-dirs", nargs="+", required=True,
                        help="ABNR_fixed_validation_30 visualization directories")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT),
                        help="root for all cross-experiment comparison artifacts")
    return parser.parse_args()

def put_label(image, label):
    canvas = cv2.copyMakeBorder(image, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.putText(canvas, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas

def main():
    args = parse_args()
    output = Path(args.output).resolve()
    analysis_root = Path(args.analysis_root).resolve()
    try:
        output.relative_to(analysis_root)
    except ValueError as exc:
        raise ValueError(
            f"Cross-experiment comparison output must be inside {analysis_root}") from exc
    output.mkdir(parents=True, exist_ok=True)
    roots = [Path(p).resolve() for p in args.sample_dirs]
    if len(roots) != len(args.labels):
        raise ValueError("--sample-dirs and --labels must have the same length")

    sample_names = sorted(
        p.name for p in roots[0].iterdir()
        if p.is_dir() and (p / "frame_059.png").is_file()
    )
    rows = []
    analysis_rows = []
    written = 0
    for sample_name in sample_names:
        panels = []
        for root, label in zip(roots, args.labels):
            frame = root / sample_name / "frame_059.png"
            image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Cannot read {frame}")
            panels.append(put_label(image, label))
        comparison = np.concatenate(panels, axis=1)
        out_path = output / f"{sample_name}_frame059_cross{len(roots)}.png"
        cv2.imwrite(str(out_path), comparison)
        rows.append(comparison)
        # Adjacent panels are already display-normalized PNGs.  Record simple
        # pairwise MAE/RMSE for objective change tracking without altering them.
        panel_stats = []
        for i in range(1, len(panels)):
            a = cv2.imread(str(roots[0] / sample_name / "frame_059.png"), cv2.IMREAD_COLOR)
            b = cv2.imread(str(roots[i] / sample_name / "frame_059.png"), cv2.IMREAD_COLOR)
            diff = a.astype(np.float32) - b.astype(np.float32)
            panel_stats.append({"against": args.labels[i], "mae": float(np.abs(diff).mean()),
                                "rmse": float(np.sqrt(np.mean(diff * diff)))})
        analysis_rows.append({"sample": sample_name, "reference": args.labels[0], "comparisons": panel_stats})
        written += 1

    if rows:
        overview = np.concatenate(rows, axis=0)
        cv2.imwrite(str(output / f"fixed_validation_30_frame059_cross{len(roots)}_overview.png"), overview)
    analysis_root.mkdir(parents=True, exist_ok=True)
    stem = output.name
    payload = {"labels": args.labels, "sample_count": written, "samples": analysis_rows}
    (output / f"{stem}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Validation comparison: {stem}", "", "| sample | against | MAE (8-bit PNG) | RMSE (8-bit PNG) |", "|---|---|---:|---:|"]
    for row in analysis_rows:
        for stat in row["comparisons"]:
            lines.append(f"| {row['sample']} | {stat['against']} | {stat['mae']:.4f} | {stat['rmse']:.4f} |")
    (output / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {written} sample comparisons to {output}", flush=True)

if __name__ == "__main__":
    main()
