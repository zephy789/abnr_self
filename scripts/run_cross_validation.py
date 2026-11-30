"""Run one exact-checkpoint validation under an archived network snapshot.

This is intentionally a small launcher around the existing train/train_quant
pipelines.  It builds the validation YAML in memory, writes it below the
requested output directory, activates the checkpoint's archived arch package
before importing the training pipeline, and then runs --val_only.
"""

import argparse
import copy
import importlib
import os
import sys
import tempfile
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"

def activate_snapshot(snapshot_root):
    snapshot_root = Path(snapshot_root).resolve()
    sys.path.insert(0, str(snapshot_root))
    sys.path.insert(1, str(CODE_ROOT))
    sys.dont_write_bytecode = True
    importlib.invalidate_caches()
    # The archived package contains the exact target module; current archs
    # supplies only dependencies absent from older snapshots.
    import archs
    current_archs = str(CODE_ROOT / "archs")
    if current_archs not in list(archs.__path__):
        archs.__path__.append(current_archs)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-opt", required=True)
    parser.add_argument("--pth", required=True)
    parser.add_argument("--output", default=None,
                        help="validation output; default is inferred below the checkpoint's source experiment")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--mode", choices=("float", "quant"), required=True)
    parser.add_argument("--distiller", default=None)
    parser.add_argument("--python-module", choices=("train", "train_quant"), default=None)
    parser.add_argument("--dataset-root", default=(
        "/defaultShare/oritek_datasets/user-fs/c0367/02_dataset/20260310_abnr_darkness/"
        "fixed_validation_30"))
    parser.add_argument("--dataset-name", default="ABNR_fixed_validation_30")
    return parser.parse_args()

def source_experiment_and_iteration(pth):
    pth = Path(pth).resolve()
    if pth.parent.name != "models":
        raise ValueError(
            "Checkpoint must be experiments/<experiment>/models/<checkpoint>.pth so validation "
            "can be written back to its source experiment")
    iteration = pth.stem.removeprefix("net_g_")
    return pth.parent.parent, iteration

def main():
    args = parse_args()
    source_experiment, iteration = source_experiment_and_iteration(args.pth)
    default_output = source_experiment / "validation" / args.dataset_name / f"iter_{iteration}"
    output = Path(args.output).resolve() if args.output else default_output
    try:
        output.relative_to(source_experiment)
    except ValueError as exc:
        raise ValueError(
            f"Single-checkpoint validation output must stay below source experiment {source_experiment}; "
            "use the repository analysis/ workflow only after validating each checkpoint") from exc
    output.mkdir(parents=True, exist_ok=True)

    with open(args.base_opt, "r", encoding="utf-8") as handle:
        opt = yaml.safe_load(handle)

    iter_name = output.name
    # train.py appends opt["name"] to path.experiments_root; using the
    # iteration directory name makes that resolution land exactly at output.
    opt["name"] = iter_name
    opt.setdefault("save_type", "rgb")
    opt.setdefault("out_bl", 0)
    opt.setdefault("path", {})
    opt["path"]["experiments_root"] = str(output.parent)
    opt["path"]["validation_root"] = str(output)
    opt["path"]["pretrain_network_g"] = str(Path(args.pth).resolve())
    opt["path"]["strict_load_g"] = True
    opt["datasets"]["val"] = {
        "name": args.dataset_name,
        "type": "FixedLinearRawValidationDataset",
        "dataroot": str(Path(args.dataset_root).resolve()),
    }
    opt["val"] = {
        "val_freq": 1000,
        "save_img": True,
        "pbar": True,
        "preview_black_level": 0,
        "subtract_sample_black_level": True,
        "preview_target_mean": 0.18,
        "preview_max_gain": 24.0,
        "preview_gamma": 2.2,
        "rgb_save_frame_count": 10,
    }
    opt.setdefault("logger", {})["use_tb_logger"] = False

    if args.mode == "quant":
        if args.distiller:
            opt.setdefault("distiller", {})["yml_pth"] = str(Path(args.distiller).resolve())
        opt.setdefault("distiller", {})["enable"] = 1
        opt.setdefault("network_g", {})["quant"] = 0

    config_file = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=f"_{iter_name}_validation_config.yml",
        prefix="abnr_cross_val_",
        delete=False,
        encoding="utf-8",
    )
    config_path = Path(config_file.name)
    with config_file as handle:
        yaml.safe_dump(opt, handle, sort_keys=False)

    activate_snapshot(args.snapshot)
    module_name = args.python_module or ("train_quant" if args.mode == "quant" else "train")
    pipeline = importlib.import_module(module_name)
    sys.argv = [
        module_name,
        "-opt",
        str(config_path),
        "--val_only",
    ]
    pipeline.train_pipeline(str(PROJECT_ROOT))

if __name__ == "__main__":
    main()
