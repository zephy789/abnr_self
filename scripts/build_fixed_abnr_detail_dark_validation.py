#!/usr/bin/env python3
"""Build a deterministic dark ABNR validation set biased toward detail/edge/texture.

The standard fixed validation builder selects diverse images.  This builder is
for visual stress comparison: it scores source images by edge/detail maps and
RAW high-frequency content, then keeps the generated crop with the strongest
detail map for each chosen source.
"""
import argparse
import json
import random
import sys
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'code'))
from data.LinearRaw_dataset import LinearRawDataset  # noqa: E402

WHITE_LEVEL = 4095.0

def _safe_percentile(array, q):
    return float(np.percentile(array, q)) if array.size else 0.0

def _source_fingerprint(raw_path, thumb_size=32):
    """Return a compact, exposure-normalized fingerprint for source dedupe.

    Adjacent captures of the same scene often have different filenames.  A
    normalized luma thumbnail catches these duplicates while allowing global
    brightness/exposure differences.
    """
    raw = np.load(raw_path, mmap_mode='r')
    stride = max(1, min(raw.shape[-2:]) // thumb_size)
    thumb = np.asarray(raw[:, ::stride, ::stride], dtype=np.float32).mean(axis=0)
    thumb = cv2.resize(thumb, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
    thumb -= float(thumb.mean())
    norm = float(np.linalg.norm(thumb))
    if norm > 1e-8:
        thumb /= norm
    return thumb.reshape(-1).astype(np.float32)

def _source_id(path):
    """Stable source identity; filename is retained and content digest catches aliases."""
    raw = np.load(path, mmap_mode='r')
    stride = max(1, min(raw.shape[-2:]) // 64)
    thumb = np.asarray(raw[:, ::stride, ::stride], dtype=np.float32)
    return hashlib.sha1(thumb.tobytes()).hexdigest()

def _source_texture_score(raw_path, map_path=None, thumb_size=160):
    raw = np.load(raw_path, mmap_mode='r')
    stride = max(1, min(raw.shape[-2:]) // thumb_size)
    raw_thumb = np.asarray(raw[:, ::stride, ::stride], dtype=np.float32) / WHITE_LEVEL
    luma = raw_thumb.mean(axis=0)
    grad_x = np.abs(np.diff(luma, axis=1)).mean()
    grad_y = np.abs(np.diff(luma, axis=0)).mean()
    lap = np.abs(
        luma[1:-1, 1:-1] * 4.0
        - luma[:-2, 1:-1]
        - luma[2:, 1:-1]
        - luma[1:-1, :-2]
        - luma[1:-1, 2:]
    ).mean() if min(luma.shape) >= 3 else 0.0

    map_mean = map_p90 = map_p99 = map_density = 0.0
    if map_path is not None and map_path.is_file():
        detail_map = np.load(map_path, mmap_mode='r')
        map_thumb = np.asarray(detail_map[..., ::stride, ::stride], dtype=np.float32)
        map_mean = float(map_thumb.mean())
        map_p90 = _safe_percentile(map_thumb, 90)
        map_p99 = _safe_percentile(map_thumb, 99)
        map_density = float((map_thumb > 0.25).mean())

    # Standardize later; this raw sum is only a convenient persisted diagnostic.
    score_terms = np.asarray(
        [map_mean, map_p90, map_p99, map_density, float(grad_x + grad_y), float(lap)],
        dtype=np.float64)
    return score_terms

def select_detail_rich_sources(gt_folder, map_folder, count, pool_multiplier,
                               similarity_threshold=0.985):
    paths = sorted(Path(gt_folder).glob('*.npy'))
    map_root = Path(map_folder) if map_folder else None
    rows = []
    for idx, path in enumerate(paths):
        map_path = map_root / path.name if map_root is not None else None
        terms = _source_texture_score(path, map_path)
        fingerprint = _source_fingerprint(path)
        source_id = _source_id(path)
        rows.append((idx, path, terms, fingerprint, source_id))
        if (idx + 1) % 100 == 0:
            print(f'[scan] {idx + 1}/{len(paths)} source files', flush=True)

    term_matrix = np.stack([row[2] for row in rows], axis=0)
    term_mean = term_matrix.mean(axis=0)
    term_std = np.maximum(term_matrix.std(axis=0), 1e-8)
    standardized = (term_matrix - term_mean) / term_std
    # Emphasize existing detail_map, with RAW gradients as a guard against a bad map.
    weights = np.asarray([1.0, 1.2, 0.8, 1.0, 0.7, 0.7], dtype=np.float64)
    scores = standardized @ weights

    order = np.argsort(scores)[::-1]
    pool_size = min(len(order), max(count, count * pool_multiplier))
    selected = []
    selected_fp = []
    selected_ids = set()
    # Greedy score-ordered selection with content dedupe.  The fallback pass
    # below guarantees progress if a dataset contains many near-identical
    # frames and the threshold is too strict.
    for i in order[:pool_size]:
        fp = rows[i][3]
        if rows[i][4] in selected_ids:
            continue
        if any(float(np.dot(fp, prev)) >= similarity_threshold for prev in selected_fp):
            continue
        selected.append(i)
        selected_fp.append(fp)
        selected_ids.add(rows[i][4])
        if len(selected) >= count:
            break
    if len(selected) < count:
        used_indices = set(selected)
        for i in order:
            if i not in used_indices and rows[i][4] not in selected_ids:
                selected.append(i)
                used_indices.add(i)
                selected_ids.add(rows[i][4])
                if len(selected) >= count:
                    break
    return paths, [(int(rows[i][0]), rows[i][1], float(scores[i]), rows[i][2].tolist())
                   for i in selected[:count]]

def _sample_detail_score(sample):
    detail = sample.get('detail_map')
    if detail is None:
        gt = sample['gt'].numpy().astype(np.float32)
        luma = gt.mean(axis=1)
        return float(np.abs(np.diff(luma, axis=-1)).mean() + np.abs(np.diff(luma, axis=-2)).mean())
    detail_np = detail.numpy().astype(np.float32)
    return float(detail_np.mean() + np.percentile(detail_np, 90) + 0.5 * (detail_np > 0.25).mean())

def _as_np_arrays(sample):
    arrays = {key: value.numpy().astype(np.float16) for key, value in sample.items()}
    for key in ('mv', 'wbg', 'bl_tmp'):
        if key in arrays:
            arrays[key] = arrays[key].astype(np.float32)
    return arrays

def _rggb_to_preview(raw_frame, bl_tmp, target_mean, max_gain, gamma):
    raw = np.clip(raw_frame.astype(np.float32) - bl_tmp.astype(np.float32), 0.0, None)
    h, w = raw.shape[-2:]
    rgb = np.zeros((h * 2, w * 2, 3), dtype=np.float32)
    rgb[:, :, 0] = cv2.resize(raw[0], (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
    rgb[:, :, 1] = (
        cv2.resize(raw[1], (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
        + cv2.resize(raw[2], (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
    ) * 0.5
    rgb[:, :, 2] = cv2.resize(raw[3], (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
    mean_val = float(rgb.mean())
    gain = min(max_gain, target_mean / mean_val) if mean_val > 1e-8 else 1.0
    rgb = np.clip(rgb * gain, 0.0, 1.0)
    rgb = np.power(rgb, 1.0 / gamma)
    return np.clip(np.floor(rgb * 255.0 + 0.5), 0, 255).astype(np.uint8)[:, :, ::-1], gain

def _write_previews(output, filename_stem, arrays, decline_level, target_mean, max_gain, gamma):
    preview_dir = output / 'preview'
    preview_dir.mkdir(parents=True, exist_ok=True)
    bl = arrays['bl_tmp'].astype(np.float32)
    lq_png, lq_gain = _rggb_to_preview(arrays['lq'][-1].astype(np.float32), bl, target_mean, max_gain, gamma)
    gt_png, gt_gain = _rggb_to_preview(arrays['gt'][-1].astype(np.float32), bl, target_mean, max_gain, gamma)
    gap = np.full((lq_png.shape[0], 8, 3), 255, dtype=np.uint8)
    panel = np.concatenate([lq_png, gap, gt_png], axis=1)
    label = f'{filename_stem}  decline={decline_level:.2f}  last frame  LQ-BL gain={lq_gain:.2f}  GT-BL gain={gt_gain:.2f}'
    cv2.putText(panel, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(preview_dir / f'{filename_stem}_lq_last.png'), lq_png)
    cv2.imwrite(str(preview_dir / f'{filename_stem}_gt_last.png'), gt_png)
    cv2.imwrite(str(preview_dir / f'{filename_stem}_lq_gt_last_panel.png'), panel)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--decline-min', type=float, default=20.0)
    parser.add_argument('--decline-max', type=float, default=40.0)
    parser.add_argument('--seed', type=int, default=20260813)
    parser.add_argument('--crop-tries', type=int, default=8)
    parser.add_argument('--pool-multiplier', type=int, default=4)
    parser.add_argument('--source-similarity-threshold', type=float, default=0.985,
                        help='maximum normalized-thumbnail cosine similarity between cases')
    parser.add_argument('--preview-target-mean', type=float, default=0.18)
    parser.add_argument('--preview-max-gain', type=float, default=24.0)
    parser.add_argument('--preview-gamma', type=float, default=2.2)
    args = parser.parse_args()

    with open(args.opt, encoding='utf-8') as stream:
        dataset_opt = dict(yaml.safe_load(stream)['datasets']['train'])
    dataset_opt.update(use_hflip=False, use_rot=False, decline_ratio=1.0)

    paths, selected_sources = select_detail_rich_sources(
        dataset_opt['gt'], dataset_opt.get('map'), args.count, args.pool_multiplier,
        similarity_threshold=args.source_similarity_threshold)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    levels = np.linspace(args.decline_min, args.decline_max, len(selected_sources), dtype=np.float64)

    manifest = []
    for number, ((source_idx, source_path, source_score, source_terms), level) in enumerate(
            zip(selected_sources, levels)):
        best_sample = None
        best_seed = None
        best_detail_score = -float('inf')
        for try_idx in range(max(1, args.crop_tries)):
            seed = args.seed + number * 1000 + try_idx
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            item_opt = dict(dataset_opt)
            item_opt['decline_range'] = [float(level), float(level)]
            item_opt['decline_range2'] = [float(level), float(level)]
            sample = LinearRawDataset(item_opt)[source_idx]
            detail_score = _sample_detail_score(sample)
            if detail_score > best_detail_score:
                best_sample = sample
                best_seed = seed
                best_detail_score = detail_score

        filename = f'{number:02d}_decline_{level:07.2f}_{source_path.stem}.npz'
        arrays = _as_np_arrays(best_sample)
        np.savez_compressed(output / filename, **arrays)
        _write_previews(
            output, Path(filename).stem, arrays, float(level),
            args.preview_target_mean, args.preview_max_gain, args.preview_gamma)
        manifest.append({
            'file': filename,
            'source': source_path.name,
            'source_content_id': _source_id(source_path),
            'source_index': int(source_idx),
            'decline_level': float(level),
            'seed': int(best_seed),
            'source_texture_score': float(source_score),
            'source_score_terms': {
                'map_mean': source_terms[0],
                'map_p90': source_terms[1],
                'map_p99': source_terms[2],
                'map_density_gt_0.25': source_terms[3],
                'raw_grad_mean': source_terms[4],
                'raw_lap_mean': source_terms[5],
            },
            'generated_crop_detail_score': float(best_detail_score),
        })
        print(f'[{number + 1:02d}/{len(selected_sources):02d}] {filename} '
              f'source_score={source_score:.3f} crop_score={best_detail_score:.3f}', flush=True)

    with open(output / 'manifest.json', 'w', encoding='utf-8') as stream:
        json.dump({
            'selection': 'top detail/edge/texture source score, then best fixed random crop by generated detail_map',
            'source_deduplication': {
                'rule': 'each case uses a distinct source file; normalized 32x32 luma-thumbnail cosine similarity is limited greedily',
                'similarity_threshold': float(args.source_similarity_threshold),
                'fallback': 'if fewer than count candidates satisfy threshold, remaining highest-score unused source files are used',
                'source_identity': 'SHA-1 of a 64-pixel-stride RAW thumbnail plus unique source filename',
            },
            'decline_distribution': 'linear inclusive endpoints in [decline_min, decline_max]',
            'decline_min': float(args.decline_min),
            'decline_max': float(args.decline_max),
            'storage': 'float16 npz for lq/gt/detail_map; mv/wbg/bl_tmp kept float32; loader restores float32',
            'preview': {
                'rule': 'subtract sample bl_tmp per RGGB channel, clip, convert to RGB, adaptive target mean, gamma',
                'target_mean': float(args.preview_target_mean),
                'max_gain': float(args.preview_max_gain),
                'gamma': float(args.preview_gamma),
                'frame': 'last frame',
            },
            'samples': manifest,
        }, stream, indent=2, ensure_ascii=False)

if __name__ == '__main__':
    main()
