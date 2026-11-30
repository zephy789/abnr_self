import argparse
import copy
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate a QDQ checkpoint against a teacher model.")
    parser.add_argument("--opt", type=Path, required=True, help="Test YAML used to build the dataset and network.")
    parser.add_argument("--teacher", type=Path, required=True, help="Reference checkpoint with correct color.")
    parser.add_argument("--student", type=Path, required=True, help="QDQ checkpoint to calibrate.")
    parser.add_argument("--output", type=Path, default=None, help="Output calibrated checkpoint path.")
    parser.add_argument("--steps", type=int, default=120, help="Calibration optimization steps.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Optimizer learning rate.")
    parser.add_argument("--frames", type=int, default=10, help="Frames per calibration rollout.")
    parser.add_argument("--samples", type=int, default=2, help="How many dataset items to use.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()

def load_state_dict(ckpt_path: Path):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "params" in checkpoint and isinstance(checkpoint["params"], dict):
        return checkpoint, "params", checkpoint["params"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        return checkpoint, "state_dict", checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")

def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    repo_root = args.opt.resolve().parents[3]
    sys.path.insert(0, str(repo_root / "code"))

    from archs import build_network
    from data import build_dataset

    with open(args.opt, "r") as f:
        opt = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_opt = list(opt["datasets"].values())[0]
    dataset = build_dataset(dataset_opt)
    num_samples = min(args.samples, len(dataset))
    sequences = []
    for idx in range(num_samples):
        lq = dataset[idx]["lq"].float()
        frames = min(args.frames, lq.shape[0])
        sequences.append(lq[:frames])

    teacher_net = build_network(opt["network_g"]).to(device)
    student_net = build_network(opt["network_g"]).to(device)

    _, _, teacher_sd = load_state_dict(args.teacher)
    student_ckpt, wrapped_key, student_sd = load_state_dict(args.student)
    teacher_net.load_state_dict(teacher_sd, strict=False)
    student_net.load_state_dict(student_sd, strict=False)
    teacher_net.eval()
    student_net.train()

    train_prefixes = ("conv4.", "outc.")
    for name, param in student_net.named_parameters():
        param.requires_grad = name.startswith(train_prefixes)

    optim_params = [param for param in student_net.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(optim_params, lr=args.lr)

    def rollout(model, frames):
        hidden = torch.zeros(1, 32, frames.shape[-2] // 2, frames.shape[-1] // 2, device=device)
        outputs = []
        for frame_idx in range(frames.shape[0]):
            out, hidden = model(frames[frame_idx:frame_idx + 1].to(device), hidden)
            outputs.append(out)
        return torch.stack(outputs, dim=1)

    with torch.no_grad():
        teacher_targets = [rollout(teacher_net, frames).detach() for frames in sequences]

    for step in range(args.steps):
        seq_idx = step % len(sequences)
        frames = sequences[seq_idx]
        target = teacher_targets[seq_idx]

        optimizer.zero_grad(set_to_none=True)
        pred = rollout(student_net, frames)

        loss_l1 = F.l1_loss(pred, target)
        loss_color = F.l1_loss(pred.mean(dim=(0, 3, 4)), target.mean(dim=(0, 3, 4)))
        loss = loss_l1 + 4.0 * loss_color
        loss.backward()
        optimizer.step()

        if (step + 1) % 20 == 0 or step == 0:
            print(
                f"step={step + 1} "
                f"loss={loss.item():.8f} "
                f"l1={loss_l1.item():.8f} "
                f"color={loss_color.item():.8f}"
            )

    student_net.eval()
    with torch.no_grad():
        for seq_idx, frames in enumerate(sequences):
            pred = rollout(student_net, frames)
            target = teacher_targets[seq_idx]
            diff = (pred - target).float()
            print(
                f"eval_seq={seq_idx} "
                f"mae={diff.abs().mean().item():.8f} "
                f"rmse={diff.pow(2).mean().sqrt().item():.8f} "
                f"ch_mae={[round(float(v), 6) for v in diff.abs().mean(dim=(0, 1, 3, 4)).cpu()]}"
            )

    output_path = args.output or args.student.with_name(args.student.stem + "_calibrated.pth")
    new_state_dict = copy.deepcopy(student_sd)
    calibrated_sd = student_net.state_dict()
    for key in new_state_dict:
        if key in calibrated_sd:
            new_state_dict[key] = calibrated_sd[key].detach().cpu()

    if wrapped_key is None:
        output_ckpt = new_state_dict
    else:
        output_ckpt = copy.deepcopy(student_ckpt)
        output_ckpt[wrapped_key] = new_state_dict

    torch.save(output_ckpt, output_path)
    print(f"saved={output_path}")

if __name__ == "__main__":
    main()
