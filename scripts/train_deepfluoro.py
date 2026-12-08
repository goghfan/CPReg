#!/usr/bin/env python3
"""Train CPReg K=2 conditional pose proposal model on DeepFluoro specimens."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cpreg.calibration import se3vec_from_rigid
from cpreg.deepfluoro import get_random_offset, load_deepfluoro_specimen
from cpreg.models import CPRegK2Diagonal, CPRegK2GMM
from cpreg.probabilistic import mixture_diag_nll, mixture_entropy


def train_specimen(args, sid: int, device: torch.device) -> None:
    _, isocenter, drr, transforms = load_deepfluoro_specimen(
        sid, args.size, device, args.dataset_path
    )

    if args.arch == "gmm":
        model = CPRegK2GMM(
            model_name=args.model_name,
            n_components=2,
            norm_layer="groupnorm",
            residual_component1=args.residual_component1,
        ).to(device)
    else:
        model = CPRegK2Diagonal(
            model_name=args.model_name,
            n_components=2,
            norm_layer="groupnorm",
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps = args.epochs * args.batches_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)

    out_dir = Path(args.save_root) / f"specimen_{sid:02d}_K2"
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = torch.tensor([70.0, 90.0, 50.0, 0.2, 0.1, 0.25], device=device)

    best_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        losses, k_effs = [], []
        for _ in tqdm(range(args.batches_per_epoch), desc=f"s{sid:02d} ep{epoch:04d}", leave=False):
            contrast = float(torch.empty(1).uniform_(1.0, 10.0).item())
            offset = get_random_offset(args.batch_size, device)
            pose = isocenter.compose(offset)
            with torch.no_grad():
                img = drr(None, None, None, pose=pose, bone_attenuation_multiplier=contrast)
                img = transforms(img)

            target = se3vec_from_rigid(offset)
            if args.arch == "gmm":
                logits, means, _ = model.forward_raw(img)
                dist = model(img)
                nll = -dist.log_prob(target).mean()
            else:
                logits, means, sigma = model.forward_raw(img)
                nll = mixture_diag_nll(logits, means, sigma, target)

            entropy, k_eff = mixture_entropy(logits)
            sep = torch.linalg.vector_norm((means[:, 0] - means[:, 1]) / scale, dim=-1)
            repulsion = torch.exp(-sep.square() / (2.0 * args.repulsion_margin ** 2)).mean()
            loss = nll - args.alpha_entropy * entropy + args.repulsion_lambda * repulsion

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss encountered.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            losses.append(float(loss.detach()))
            k_effs.append(float(k_eff))

        mean_loss = float(np.mean(losses))
        print(f"[s{sid:02d}] ep={epoch:04d} loss={mean_loss:.5f} K_eff={np.mean(k_effs):.4f}", flush=True)
        if mean_loss < best_loss:
            best_loss = mean_loss
            payload = {
                "epoch": epoch,
                "best_loss": best_loss,
                "model_state_dict": model.state_dict(),
                "model_name": args.model_name,
                "norm_layer": "groupnorm",
                "n_components": 2,
                "size": args.size,
                "residual_component1": args.residual_component1 if args.arch == "gmm" else False,
            }
            torch.save(payload, out_dir / "gmm_model_best.pth")

    print(f"Saved best checkpoint to {out_dir / 'gmm_model_best.pth'}")


def parse_args():
    ap = argparse.ArgumentParser(description="Train CPReg K=2 on DeepFluoro.")
    ap.add_argument("--dataset_path", type=str, required=True, help="Path to ipcai_2020_full_res_data.h5")
    ap.add_argument("--save_root", type=str, required=True, help="Directory for specimen checkpoints")
    ap.add_argument("--ids", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--arch", choices=["gmm", "diagonal"], default="gmm")
    ap.add_argument("--model_name", type=str, default="resnet18")
    ap.add_argument("--residual_component1", action="store_true", default=True)
    ap.add_argument("--no_residual_component1", dest="residual_component1", action="store_false")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batches_per_epoch", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--alpha_entropy", type=float, default=0.01)
    ap.add_argument("--repulsion_lambda", type=float, default=0.05)
    ap.add_argument("--repulsion_margin", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    for sid in args.ids:
        torch.manual_seed(args.seed + sid)
        train_specimen(args, sid, device)


if __name__ == "__main__":
    main()
