#!/usr/bin/env python3
"""Generate noise-aware edge/detail maps from packed Bayer GT arrays."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter

SCHARR_X = np.array(
    [[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]],
    dtype=np.float32,
) / 16.0

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--black-level", type=float, default=0.0)
    parser.add_argument("--white-level", type=float, default=4095.0)
    return parser.parse_args()

def robust_normalize(image, percentile=99.7):
    positive = image[image > 1e-8]
    if positive.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    scale = float(np.percentile(positive, percentile))
    if scale <= 1e-8:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip(image / scale, 0.0, 1.0).astype(np.float32)

def noise_gate(image, size, center_weight, mad_weight):
    center = median_filter(image, size=size, mode="reflect")
    mad = 1.4826 * median_filter(np.abs(image - center), size=size, mode="reflect")
    mad_floor = float(np.percentile(mad, 25.0))
    threshold = center_weight * center + mad_weight * np.maximum(mad, mad_floor)
    return np.maximum(image - threshold, 0.0).astype(np.float32)

def scharr_features(image):
    dx_channels = []
    dy_channels = []
    for channel in image:
        dx = cv2.filter2D(channel, -1, SCHARR_X, borderType=cv2.BORDER_REFLECT_101)
        dy = cv2.filter2D(channel, -1, SCHARR_X.T, borderType=cv2.BORDER_REFLECT_101)
        dx_channels.append(dx)
        dy_channels.append(dy)

    dx_channels = np.stack(dx_channels, axis=0)
    dy_channels = np.stack(dy_channels, axis=0)
    jxx = gaussian_filter(np.mean(dx_channels * dx_channels, axis=0), sigma=1.0)
    jyy = gaussian_filter(np.mean(dy_channels * dy_channels, axis=0), sigma=1.0)
    jxy = gaussian_filter(np.mean(dx_channels * dy_channels, axis=0), sigma=1.0)
    energy = np.sqrt(np.maximum(jxx + jyy, 0.0))
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
    return energy.astype(np.float32), np.clip(coherence, 0.0, 1.0).astype(np.float32)

def remove_small_components(image, threshold=0.08, min_area=6):
    support = (image >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
    keep = np.zeros_like(support)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == label] = 1
    return image * keep

def build_maps(raw, black_level, white_level):
    if raw.ndim != 3 or raw.shape[0] != 4:
        raise ValueError(f"Expected packed Bayer shape [4, H, W], got {raw.shape}")

    linear = np.clip(
        (raw.astype(np.float32) - black_level) / (white_level - black_level),
        0.0,
        1.0,
    )
    log_image = np.log1p(20.0 * linear) / np.log(21.0)

    smooth_06 = gaussian_filter(log_image, sigma=(0.0, 0.6, 0.6), mode="reflect")
    smooth_12 = gaussian_filter(log_image, sigma=(0.0, 1.2, 1.2), mode="reflect")
    smooth_24 = gaussian_filter(log_image, sigma=(0.0, 2.4, 2.4), mode="reflect")

    gradient_06, coherence_06 = scharr_features(smooth_06)
    gradient_12, coherence_12 = scharr_features(smooth_12)
    band_06_12 = np.sqrt(np.mean((smooth_06 - smooth_12) ** 2, axis=0))
    band_12_24 = np.sqrt(np.mean((smooth_12 - smooth_24) ** 2, axis=0))

    gradient_06 = noise_gate(gradient_06, size=9, center_weight=0.20, mad_weight=1.15)
    gradient_12 = noise_gate(gradient_12, size=9, center_weight=0.15, mad_weight=0.95)
    band_06_12 = noise_gate(band_06_12, size=9, center_weight=0.30, mad_weight=1.50)
    band_12_24 = noise_gate(band_12_24, size=9, center_weight=0.20, mad_weight=1.10)

    grad_fine = robust_normalize(gradient_06)
    grad_mid = robust_normalize(gradient_12)
    band_fine = robust_normalize(band_06_12)
    band_mid = robust_normalize(band_12_24)

    orientation_support = np.sqrt(coherence_06 * coherence_12)
    edge = np.sqrt(grad_fine * grad_mid) * orientation_support ** 1.25
    structure_support = np.sqrt(grad_mid * band_mid)
    detail = (
        band_fine
        * (0.20 + 0.80 * structure_support)
        * (0.30 + 0.70 * orientation_support)
    )

    edge[edge < 0.10] = 0.0
    detail[detail < 0.06] = 0.0
    edge = remove_small_components(edge, threshold=0.10, min_area=8)
    detail = remove_small_components(detail, threshold=0.06, min_area=5)

    edge = gaussian_filter(maximum_filter(edge, size=3), sigma=0.65, mode="reflect")
    detail = gaussian_filter(detail, sigma=0.50, mode="reflect")
    edge = np.clip(edge, 0.0, 1.0).astype(np.float32)
    detail = np.clip(detail, 0.0, 1.0).astype(np.float32)
    combined = np.maximum(edge, 0.75 * detail).astype(np.float32)
    return linear, edge, detail, combined

def raw_preview(linear):
    rgb = np.stack(
        [linear[0], 0.5 * (linear[1] + linear[2]), linear[3]], axis=-1
    )
    scale = max(float(np.percentile(rgb, 99.7)), 1e-4)
    rgb = np.clip(rgb / scale, 0.0, 1.0) ** (1.0 / 2.2)
    return np.round(rgb[:, :, ::-1] * 255.0).astype(np.uint8)

def colorize(image):
    gray = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)

def add_title(image, title):
    header = np.full((42, image.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(
        header,
        title,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([header, image], axis=0)

def save_case(output_dir, stem, raw, black_level, white_level):
    case_dir = output_dir / stem
    case_dir.mkdir(parents=True, exist_ok=True)
    linear, edge, detail, combined = build_maps(raw, black_level, white_level)
    preview = raw_preview(linear)
    edge_color = colorize(edge)
    detail_color = colorize(detail)
    combined_color = colorize(combined)
    overlay = cv2.addWeighted(preview, 0.62, combined_color, 0.38, 0.0)

    cv2.imwrite(str(case_dir / "source_preview.png"), preview)
    cv2.imwrite(str(case_dir / "edge_map.png"), np.round(edge * 65535.0).astype(np.uint16))
    cv2.imwrite(str(case_dir / "detail_map.png"), np.round(detail * 65535.0).astype(np.uint16))
    cv2.imwrite(
        str(case_dir / "combined_map.png"),
        np.round(combined * 65535.0).astype(np.uint16),
    )
    cv2.imwrite(str(case_dir / "overlay.png"), overlay)
    np.save(
        case_dir / "edge_detail_map.npy",
        np.stack([edge, detail], axis=0).astype(np.float16),
    )

    panels = [
        add_title(preview, "Source preview"),
        add_title(edge_color, "Edge map"),
        add_title(detail_color, "Detail map"),
        add_title(combined_color, "Combined map"),
        add_title(overlay, "Overlay"),
    ]
    panel = np.concatenate(panels, axis=1)
    cv2.imwrite(str(case_dir / "panel.png"), panel)

    return panel, {
        "case": stem,
        "raw_mean": float(raw.mean()),
        "raw_p99_7": float(np.percentile(raw, 99.7)),
        "edge_coverage_0_1": float(np.mean(edge > 0.1)),
        "detail_coverage_0_1": float(np.mean(detail > 0.1)),
        "combined_coverage_0_1": float(np.mean(combined > 0.1)),
        "edge_mean": float(edge.mean()),
        "detail_mean": float(detail.mean()),
    }

def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    rows = []
    for filename in args.files:
        path = args.input_dir / filename
        raw = np.load(path)
        panel, row = save_case(
            args.output_dir,
            path.stem,
            raw,
            args.black_level,
            args.white_level,
        )
        panels.append(panel)
        rows.append(row)
        print(
            f"{filename}: edge={row['edge_coverage_0_1']:.3%}, "
            f"detail={row['detail_coverage_0_1']:.3%}, "
            f"combined={row['combined_coverage_0_1']:.3%}"
        )

    cv2.imwrite(str(args.output_dir / "contact_sheet.png"), np.concatenate(panels, axis=0))
    with (args.output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "parameters.json").open("w") as handle:
        json.dump(
            {
                "black_level": args.black_level,
                "white_level": args.white_level,
                "log_gain": 20.0,
                "gaussian_sigmas": [0.6, 1.2, 2.4],
                "map_channels": ["edge", "detail"],
                "source_files": args.files,
            },
            handle,
            indent=2,
        )

if __name__ == "__main__":
    main()
