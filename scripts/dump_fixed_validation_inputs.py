#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

def packed_to_bgr(raw, black_level, target_mean=0.18, max_gain=24.0, gamma=2.2):
    raw = np.clip(raw - black_level.reshape(4, 1, 1), 0.0, None)
    r, g1, g2, b = raw
    height, width = r.shape
    size = (width * 2, height * 2)
    rgb = np.stack([
        cv2.resize(r, size, interpolation=cv2.INTER_LINEAR),
        (cv2.resize(g1, size, interpolation=cv2.INTER_LINEAR) +
         cv2.resize(g2, size, interpolation=cv2.INTER_LINEAR)) * 0.5,
        cv2.resize(b, size, interpolation=cv2.INTER_LINEAR),
    ], axis=-1).astype(np.float32)
    mean = float(rgb.mean())
    gain = min(max_gain, target_mean / mean) if mean > 1e-8 else 1.0
    rgb = np.power(np.clip(rgb * gain, 0, 1), 1.0 / gamma)
    return np.round(rgb[:, :, ::-1] * 255).astype(np.uint8), gain

def label(image, text):
    result = cv2.copyMakeBorder(image, 38, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(result, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--frames', type=int, default=10)
    args = parser.parse_args()
    source = Path(args.input)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = source / 'manifest.json'
    metadata = {}
    if manifest_path.exists():
        with open(manifest_path, encoding='utf-8') as stream:
            metadata = {item['file']: item for item in json.load(stream)['samples']}

    written = 0
    for sample_path in sorted(source.glob('*.npz')):
        with np.load(sample_path) as sample:
            lq = sample['lq'].astype(np.float32)
            gt = sample['gt'].astype(np.float32)
            black_level = sample['bl_tmp'].astype(np.float32).reshape(4)
        sample_dir = output / sample_path.stem
        sample_dir.mkdir(exist_ok=True)
        info = metadata.get(sample_path.name, {})
        decline = info.get('decline_level', 'unknown')
        first = max(0, len(lq) - args.frames)
        for frame_idx in range(first, len(lq)):
            lq_bgr, lq_gain = packed_to_bgr(lq[frame_idx], black_level)
            gt_bgr, gt_gain = packed_to_bgr(gt[frame_idx], black_level)
            lq_panel = label(lq_bgr, f'LQ-BL frame={frame_idx:02d} gain={lq_gain:.2f}x')
            gt_panel = label(gt_bgr, f'GT-BL decline={decline} gain={gt_gain:.2f}x')
            comparison = np.concatenate([lq_panel, gt_panel], axis=1)
            cv2.imwrite(str(sample_dir / f'frame_{frame_idx:03d}_lq_gt.png'), comparison)
            written += 1
        print(f'{sample_path.name}: frames {first}-{len(lq)-1}', flush=True)
    print(f'Wrote {written} LQ/GT comparisons to {output}', flush=True)

if __name__ == '__main__':
    main()
