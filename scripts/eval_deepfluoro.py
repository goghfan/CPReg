#!/usr/bin/env python3
"""Evaluate CPReg multi-start registration on DeepFluoro."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffdrr.metrics import MultiscaleNormalizedCrossCorrelation2d

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cpreg.deepfluoro import Evaluator, load_deepfluoro_specimen
from cpreg.models import load_checkpoint_model
from cpreg.optimizer import (
    DEFAULT_SIGMA,
    extract_distribution_params,
    generate_candidates,
    run_multistart_registration,
)


def summarize_metrics(df: pd.DataFrame, label: str) -> None:
    tre = df["final_tre"].to_numpy(dtype=float)
    print(
        f"[{label:12s}] N={len(df):3d} | "
        f"Mean={tre.mean():.4f} | Med={np.median(tre):.4f} | "
        f"P95={np.percentile(tre, 95):.4f} | Max={tre.max():.4f} | "
        f"SMSR(<1mm)={100.0 * np.mean(tre < 1.0):.2f}% ({int((tre < 1.0).sum())}/{len(df)}) | "
        f"<5mm={100.0 * np.mean(tre < 5.0):.2f}%"
    )


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate CPReg on DeepFluoro.")
    ap.add_argument("--dataset_path", type=str, required=True, help="Path to ipcai_2020_full_res_data.h5")
    ap.add_argument("--ckpt_root", type=str, required=True, help="Root containing specimen_XX_K2/gmm_model_best.pth")
    ap.add_argument("--out_dir", type=str, default="outputs/deepfluoro")
    ap.add_argument("--ids", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument(
        "--strategy",
        choices=["mixture", "single_component", "moment_matched", "single_start"],
        default="mixture",
        help="Proposal sampling strategy",
    )
    ap.add_argument("--n_starts", type=int, default=4)
    ap.add_argument("--short_steps", type=int, default=60)
    ap.add_argument("--long_steps", type=int, default=200)
    ap.add_argument("--fixed_sigma", type=float, nargs=6, default=list(DEFAULT_SIGMA))
    ap.add_argument("--use_learned_sigma", action="store_true", help="Use learned diagonal std instead of fixed_sigma")
    ap.add_argument("--residual_component1", action="store_true", default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--max_cases", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    criterion = MultiscaleNormalizedCrossCorrelation2d([None, 13], [0.5, 0.5]).to(device)
    fixed_sigma_t = None if args.use_learned_sigma else torch.tensor(args.fixed_sigma, device=device)

    all_rows = []
    for sid in args.ids:
        dataset, isocenter_pose, drr, transforms = load_deepfluoro_specimen(
            sid, args.size, device, args.dataset_path
        )
        ckpt_path = Path(args.ckpt_root) / f"specimen_{sid:02d}_K2" / "gmm_model_best.pth"
        model, _ = load_checkpoint_model(ckpt_path, device, residual_component1=args.residual_component1)

        n_cases = len(dataset) if args.max_cases is None else min(len(dataset), args.max_cases)
        spec_rows = []
        for idx in range(n_cases):
            t0 = time.time()
            img_raw, _ = dataset[idx]
            img = transforms(img_raw).to(device)
            evaluator = Evaluator(dataset, idx)

            with torch.no_grad():
                dist = model(img)
                pi, mu, sigma = extract_distribution_params(dist, fallback_sigma=fixed_sigma_t)

            seed = 1000 * sid + idx
            v0 = generate_candidates(
                args.strategy, mu=mu, pi=pi, sigma=sigma, seed=seed, n_starts=args.n_starts
            )
            res = run_multistart_registration(
                v0=v0,
                img=img,
                drr=drr,
                isocenter_pose=isocenter_pose,
                criterion=criterion,
                evaluator=evaluator,
                short_steps=args.short_steps,
                long_steps=args.long_steps,
            )
            row = {
                "specimen": sid,
                "idx": idx,
                "case": f"specimen{sid:02d}_xray{idx:03d}",
                "strategy": args.strategy,
                "chosen_start": res["chosen_start"],
                "init_best_tre": float(min(res["init_tres"])),
                "selected_short_tre": float(res["selected_short_tre"]),
                "final_tre": float(res["final_tre"]),
                "final_mncc": float(res["final_mncc"]),
                "succ_1mm": int(res["final_tre"] < 1.0),
                "succ_5mm": int(res["final_tre"] < 5.0),
                "time_s": round(time.time() - t0, 3),
            }
            spec_rows.append(row)
            all_rows.append(row)

        df_spec = pd.DataFrame(spec_rows)
        summarize_metrics(df_spec, f"Specimen {sid:02d}")
        df_spec.to_csv(out_dir / f"specimen_{sid:02d}_{args.strategy}.csv", index=False)

    df_all = pd.DataFrame(all_rows)
    summarize_metrics(df_all, "TOTAL")
    out_csv = out_dir / f"deepfluoro_all_{args.strategy}.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"Saved combined results to {out_csv}")


if __name__ == "__main__":
    main()
