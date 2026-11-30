#!/usr/bin/env python3
"""Build a diverse, deterministic 30-sample ABNR validation set."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'code'))
from data.LinearRaw_dataset import LinearRawDataset  # noqa: E402

def select_diverse_indices(folder, count):
    paths = sorted(Path(folder).glob('*.npy'))
    features = []
    for path in paths:
        raw = np.load(path, mmap_mode='r').astype(np.float32)
        stride = max(1, min(raw.shape[-2:]) // 128)
        thumb = raw[:, ::stride, ::stride]
        features.append([thumb.mean(), thumb.std(),
                         np.abs(np.diff(thumb, axis=-1)).mean(),
                         np.abs(np.diff(thumb, axis=-2)).mean(),
                         *thumb.mean(axis=(1, 2)).tolist()])
    features = np.asarray(features, dtype=np.float64)
    features = (features - features.mean(0)) / np.maximum(features.std(0), 1e-8)
    selected = [int(np.argmax(np.linalg.norm(features, axis=1)))]
    min_dist = np.linalg.norm(features - features[selected[0]], axis=1)
    while len(selected) < min(count, len(paths)):
        idx = int(np.argmax(min_dist))
        selected.append(idx)
        min_dist = np.minimum(min_dist, np.linalg.norm(features - features[idx], axis=1))
    return paths, selected

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--seed', type=int, default=20260310)
    args = parser.parse_args()
    with open(args.opt, encoding='utf-8') as stream:
        dataset_opt = dict(yaml.safe_load(stream)['datasets']['train'])
    dataset_opt.update(use_hflip=False, use_rot=False, decline_ratio=1.0)
    paths, indices = select_diverse_indices(dataset_opt['gt'], args.count)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    decline_range = dataset_opt['decline_range']
    positions = np.linspace(0.0, 1.0, len(indices))
    levels = decline_range[0] + (decline_range[1] - decline_range[0]) * positions ** 2
    manifest = []
    for number, (source_idx, level) in enumerate(zip(indices, levels)):
        seed = args.seed + number
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        item_opt = dict(dataset_opt)
        item_opt['decline_range'] = [float(level), float(level)]
        item_opt['decline_range2'] = [float(level), float(level)]
        sample = LinearRawDataset(item_opt)[source_idx]
        filename = f'{number:02d}_decline_{level:07.2f}_{paths[source_idx].stem}.npz'
        arrays = {key: value.numpy().astype(np.float16) for key, value in sample.items()}
        for key in ('mv', 'wbg', 'bl_tmp'):
            arrays[key] = arrays[key].astype(np.float32)
        np.savez_compressed(output / filename, **arrays)
        manifest.append({'file': filename, 'source': paths[source_idx].name,
                         'source_index': source_idx, 'decline_level': float(level),
                         'seed': seed})
        print(f'[{number + 1:02d}/{len(indices):02d}] {filename}', flush=True)
    with open(output / 'manifest.json', 'w', encoding='utf-8') as stream:
        json.dump({'selection': 'standardized-feature farthest-point sampling',
                   'decline_distribution': 'quadratic density toward decline_range minimum, inclusive endpoints',
                   'storage': 'float16 npz; loader restores float32',
                   'samples': manifest}, stream, indent=2, ensure_ascii=False)

if __name__ == '__main__':
    main()
