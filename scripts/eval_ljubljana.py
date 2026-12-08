#!/usr/bin/env python3
"""Evaluate CPReg multi-start registration on Ljubljana DSA (AP and LAT views)."""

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

from cpreg.ljubljana import Evaluator, load_ljubljana_specimen
from cpreg.models import load_checkpoint_model
from cpreg.optimizer import extract_distribution_params, generate_candidates, run_multistart_registration


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate CPReg on Ljubljana DSA.")
    ap.add_argument("--dataset_path", type=str, required=True, help="Path to ljubljana.h5")
    ap.add_argument("--ckpt_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="outputs/ljubljana")
    ap.add_argument("--ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--views", type=str, nargs="+", default=["ap", "lat"])
    ap.add_argument(
        "--strategy",
        choices=["mixture", "single_component", "moment_matched", "single_start"],
        default="single_component",
    )
    ap.add_argument("--n_starts", type=int, default=4)
    ap.add_argument("--short_steps", type=int, default=1000)
    ap.add_argument("--long_steps", type=int, default=4000)
    ap.add_argument("--fixed_sigma", type=float, nargs=6, default=[30.0, 30.0, 30.0, 0.1, 0.1, 0.25])
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    criterion = MultiscaleNormalizedCrossCorrelation2d([None, 13], [0.5, 0.5]).to(device)
    fixed_sigma_t = torch.tensor(args.fixed_sigma, device=device)

    rows = []
    for sid in args.ids:
        for view in args.views:
            t0 = time.time()
            subject, isocenter_pose, drr, _, img_gt, _ = load_ljubljana_specimen(
                sid, view, device, args.dataset_path
            )
            evaluator = Evaluator(subject, sid)
            ckpt_path = Path(args.ckpt_root) / f"specimen_{sid:02d}_{view}_K2" / "gmm_model_best.pth"
            model, _ = load_checkpoint_model(ckpt_path, device)

            with torch.no_grad():
                dist = model(img_gt)
                pi, mu, sigma = extract_distribution_params(dist, fallback_sigma=fixed_sigma_t)

            seed = 1000 * sid + (0 if view == "ap" else 500)
            v0 = generate_candidates(
                args.strategy, mu=mu, pi=pi, sigma=sigma, seed=seed, n_starts=args.n_starts
            )
            res = run_multistart_registration(
                v0=v0,
                img=img_gt,
                drr=drr,
                isocenter_pose=isocenter_pose,
                criterion=criterion,
                evaluator=evaluator,
                short_steps=args.short_steps,
                long_steps=args.long_steps,
                serial_short=True,
            )
            rows.append(
                {
                    "subject_id": sid,
                    "view": view.upper(),
                    "chosen_start": res["chosen_start"],
                    "final_tre": float(res["final_tre"]),
                    "final_mncc": float(res["final_mncc"]),
                    "succ_1mm": int(res["final_tre"] < 1.0),
                    "time_s": round(time.time() - t0, 2),
                }
            )
            print(f"[s{sid:02d} {view.upper()}] TRE={res['final_tre']:.4f} mm | MNCC={res['final_mncc']:.4f}")

    df = pd.DataFrame(rows)
    for tag, sub in [("AP", df[df["view"] == "AP"]), ("LAT", df[df["view"] == "LAT"]), ("TOTAL", df)]:
        if len(sub) > 0:
            tre = sub["final_tre"].to_numpy()
            print(
                f"[{tag:5s}] N={len(sub):2d} | Mean={tre.mean():.2f} +/- {tre.std():.2f} mm | "
                f"SMSR(<1mm)={100.0 * np.mean(tre < 1.0):.2f}%"
            )
    out_csv = out_dir / f"ljubljana_all_{args.strategy}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved Ljubljana results to {out_csv}")


if __name__ == "__main__":
    main()
