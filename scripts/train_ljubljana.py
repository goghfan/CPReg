#!/usr/bin/env python3
"""Train CPReg K=2 fixed-covariance model on Ljubljana DSA (AP/LAT)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cpreg.calibration import se3vec_from_rigid
from cpreg.ljubljana import get_random_offset, load_ljubljana_specimen
from cpreg.models import CPRegK2FixedSigma
from cpreg.probabilistic import mixture_entropy


def train_one(args, subject_id: int, view: str, device: torch.device) -> None:
    _, isocenter, drr, transforms, _, _ = load_ljubljana_specimen(
        subject_id, view, device, args.dataset_path
    )
    model = CPRegK2FixedSigma(
        model_name=args.model_name,
        n_components=2,
        norm_layer="groupnorm",
        fixed_sigma_diag=tuple(args.fixed_sigma_diag),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps = args.epochs * args.batches_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)

    out_dir = Path(args.save_root) / f"specimen_{subject_id:02d}_{view}_K2"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    history = []

    for epoch in range(args.epochs):
        model.train()
        stats = []
        for _ in tqdm(range(args.batches_per_epoch), desc=f"s{subject_id:02d}_{view} ep{epoch:04d}", leave=False):
            contrast = float(torch.empty(1).uniform_(1.0, 10.0).item())
            offset = get_random_offset(view, args.batch_size, device)
            pose = isocenter.compose(offset)
            with torch.no_grad():
                img = drr(None, None, None, pose=pose, bone_attenuation_multiplier=contrast)
                img = transforms(img)

            v_gt = se3vec_from_rigid(offset)
            logits, means = model.forward_raw(img)
            dist = model(img)
            entropy, k_eff = mixture_entropy(logits)
            nll = -dist.log_prob(v_gt).mean()

            sigma = model.fixed_sigma_diag.to(device)
            sep = torch.linalg.vector_norm((means[:, 0] - means[:, 1]) / sigma, dim=-1)
            repulsion = torch.relu(args.repulsion_margin - sep).pow(2).mean()
            loss = nll - args.alpha_entropy * entropy + args.beta_repulsion * repulsion

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite Ljubljana K=2 loss encountered.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            stats.append({"loss": float(loss.detach()), "nll": float(nll.detach()), "k_eff": float(k_eff)})

        mean_stats = {k: float(np.mean([x[k] for x in stats])) for k in stats[0]}
        mean_stats["epoch"] = epoch
        history.append(mean_stats)
        print(
            f"[{subject_id:02d}_{view}] ep={epoch:04d} loss={mean_stats['loss']:.5f} "
            f"nll={mean_stats['nll']:.5f} K_eff={mean_stats['k_eff']:.4f}",
            flush=True,
        )

        if mean_stats["loss"] < best_loss:
            best_loss = mean_stats["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "best_loss": best_loss,
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model_name,
                    "n_components": 2,
                    "norm_layer": "groupnorm",
                    "fixed_sigma_diag": tuple(args.fixed_sigma_diag),
                    "subject_id": subject_id,
                    "view": view,
                },
                out_dir / "gmm_model_best.pth",
            )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved: {out_dir / 'gmm_model_best.pth'}")


def parse_args():
    ap = argparse.ArgumentParser(description="Train CPReg K=2 on Ljubljana DSA.")
    ap.add_argument("--dataset_path", type=str, required=True, help="Path to ljubljana.h5")
    ap.add_argument("--save_root", type=str, required=True)
    ap.add_argument("--ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--views", type=str, nargs="+", default=["ap", "lat"])
    ap.add_argument("--model_name", type=str, default="resnet18")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batches_per_epoch", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha_entropy", type=float, default=0.01)
    ap.add_argument("--beta_repulsion", type=float, default=0.01)
    ap.add_argument("--repulsion_margin", type=float, default=1.0)
    ap.add_argument("--fixed_sigma_diag", type=float, nargs=6, default=[30.0, 30.0, 30.0, 0.1, 0.1, 0.25])
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    for sid in args.ids:
        for view in args.views:
            torch.manual_seed(args.seed + sid * 10 + (0 if view == "ap" else 1))
            train_one(args, sid, view, device)


if __name__ == "__main__":
    main()
