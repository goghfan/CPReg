"""Multi-start candidate generation, MNCC short probing, and Adam refinement."""

from typing import Literal, Optional

import torch

from .calibration import poses_from_se3

SamplingStrategy = Literal[
    "mixture",
    "single_component",
    "moment_matched",
    "single_start",
]

DEFAULT_SIGMA = (70.0, 90.0, 50.0, 0.2, 0.1, 0.25)


def ncc_batch(criterion, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Evaluate batch MNCC similarity cleanly even for batch size 1."""
    if pred.shape[0] != tgt.shape[0]:
        if tgt.shape[0] == 1:
            tgt = tgt.expand_as(pred)
        elif pred.shape[0] == 1:
            pred = pred.expand_as(tgt)
        else:
            raise ValueError(f"Batch mismatch pred {pred.shape} vs tgt {tgt.shape}")
    score = criterion(pred, tgt)
    if isinstance(score, torch.Tensor) and score.ndim == 0:
        score = score.repeat(pred.shape[0])
    return score.view(-1)


def extract_distribution_params(dist, fallback_sigma: Optional[torch.Tensor] = None):
    """Extract (pi, mu, sigma_diag_or_cov) for a single-image K-component MixtureSameFamily."""
    pi = dist.mixture_distribution.probs[0]
    mu = dist.component_distribution.loc[0]
    if fallback_sigma is not None:
        sigma = fallback_sigma.to(mu.device, dtype=mu.dtype)
    else:
        cd = dist.component_distribution
        if hasattr(cd, "scale_tril"):
            sigma = torch.diagonal(cd.scale_tril[0], dim1=-2, dim2=-1)
        else:
            sigma = torch.tensor(DEFAULT_SIGMA, device=mu.device, dtype=mu.dtype)
    return pi, mu, sigma


def generate_candidates(
    strategy: SamplingStrategy,
    mu: torch.Tensor,
    pi: torch.Tensor,
    sigma: torch.Tensor,
    seed: int = 123,
    n_starts: int = 4,
) -> torch.Tensor:
    """Construct K_starts pose candidates on se(3).

    Args:
        strategy:
            - ``mixture``: Sample equally across the predicted mixture components.
            - ``single_component``: Highest-weight component mean + covariance perturbations.
            - ``moment_matched``: Collapse mixture to moment-matched Gaussian + perturbations.
            - ``single_start``: Primary mean only (no multi-start exploration).
        mu: (K, 6) component means.
        pi: (K,) mixture probabilities.
        sigma: (6,) or (K, 6) diagonal standard deviations.
        seed: Deterministic per-case RNG seed.
        n_starts: Number of starts (default 4; ignored for ``single_start``).
    """
    device = mu.device
    if sigma.ndim == 1:
        sig_k = sigma.unsqueeze(0).expand_as(mu)
    else:
        sig_k = sigma

    k_star = int(torch.argmax(pi).item())
    if strategy == "single_start":
        return mu[k_star : k_star + 1].clone()

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    if strategy == "mixture":
        if mu.shape[0] < 2:
            raise ValueError("mixture sampling requires at least 2 mixture components.")
        cands = [
            mu[0].clone(),
            mu[0] + sig_k[0] * torch.randn(6, generator=gen, device=device, dtype=mu.dtype),
            mu[1].clone(),
            mu[1] + sig_k[1] * torch.randn(6, generator=gen, device=device, dtype=mu.dtype),
        ]
        while len(cands) < n_starts:
            comp_i = len(cands) % 2
            cands.append(mu[comp_i] + sig_k[comp_i] * torch.randn(6, generator=gen, device=device, dtype=mu.dtype))
        return torch.stack(cands[:n_starts], dim=0)

    if strategy == "single_component":
        base = mu[k_star].clone()
        s0 = sig_k[k_star]
        cands = [base]
        while len(cands) < n_starts:
            cands.append(base + s0 * torch.randn(6, generator=gen, device=device, dtype=mu.dtype))
        return torch.stack(cands[:n_starts], dim=0)

    if strategy == "moment_matched":
        weights = pi / (pi.sum() + 1e-12)
        mu_mm = (weights[:, None] * mu).sum(dim=0)
        cov_mm = torch.zeros(6, 6, device=device, dtype=mu.dtype)
        for k in range(mu.shape[0]):
            d = (mu[k] - mu_mm).unsqueeze(1)
            cov_mm = cov_mm + float(weights[k].item()) * (torch.diag(sig_k[k] ** 2) + d @ d.t())
        cov_mm = cov_mm + 1e-6 * torch.eye(6, device=device, dtype=mu.dtype)
        l_mm = torch.linalg.cholesky(cov_mm)
        cands = [mu_mm.clone()]
        while len(cands) < n_starts:
            cands.append(mu_mm + l_mm @ torch.randn(6, generator=gen, device=device, dtype=mu.dtype))
        return torch.stack(cands[:n_starts], dim=0)

    raise ValueError(f"Unknown sampling strategy: {strategy}")


def transfer_adam_state(opt_src: torch.optim.Optimizer, opt_dst: torch.optim.Optimizer, p_src, p_dst, idx: int) -> None:
    """Copy first/second Adam moments from candidate ``idx`` into single-candidate optimizer."""
    st_src = opt_src.state.get(p_src, None)
    if st_src is None:
        return
    st_dst = opt_dst.state[p_dst]
    if "step" in st_src:
        st_dst["step"] = st_src["step"]
    for key in ("exp_avg", "exp_avg_sq"):
        if key in st_src and isinstance(st_src[key], torch.Tensor):
            val = st_src[key]
            sl = val[idx] if val.ndim >= 2 else val[0]
            st_dst[key] = sl.detach().clone().unsqueeze(0).to(p_dst.device)


def select_best_candidate(scores: torch.Tensor, min_improvement: float = 0.005) -> int:
    """Select the best candidate trajectory from short-horizon MNCC scores."""
    best_idx = int(torch.argmax(scores).item())
    if best_idx != 0 and float(scores[best_idx].item()) >= float(scores[0].item()) + float(min_improvement):
        return best_idx
    return 0


def run_multistart_registration(
    v0: torch.Tensor,
    img: torch.Tensor,
    drr,
    isocenter_pose,
    criterion,
    evaluator=None,
    short_steps: int = 60,
    long_steps: int = 200,
    min_improvement: float = 0.005,
    lr_rot: float = 7.5e-3,
    lr_trans_short: float = 7.5,
    lr_trans_long: float = 0.75,
    warmup_steps: int = 20,
    serial_short: bool = False,
):
    """Execute short-horizon MNCC probing, candidate selection, and long refinement."""
    device = v0.device
    num_starts = int(v0.shape[0])

    init_tres = (
        [float(evaluator(poses_from_se3(v0[k : k + 1], isocenter_pose).cpu()).item()) for k in range(num_starts)]
        if evaluator is not None
        else None
    )

    if num_starts == 1 or short_steps <= 0:
        chosen_start = 0
        v_init = v0[0].detach().clone()
        short_mnccs = [0.0]
        short_tres = init_tres
        opt_short, trans_s, rot_s = None, None, None
    elif not serial_short:
        trans_s = v0[:, :3].detach().clone().requires_grad_(True)
        rot_s = v0[:, 3:].detach().clone().requires_grad_(True)
        opt_short = torch.optim.Adam(
            [{"params": [rot_s], "lr": lr_rot}, {"params": [trans_s], "lr": lr_trans_short}],
            maximize=True,
        )
        sch_s = torch.optim.lr_scheduler.StepLR(opt_short, step_size=max(1, short_steps // 4), gamma=0.9)
        best_mncc = torch.full((num_starts,), -1e9, device=device)
        best_v = v0.clone()

        for _ in range(short_steps):
            opt_short.zero_grad(set_to_none=True)
            v_curr = torch.cat([trans_s, rot_s], dim=1)
            pred = drr(None, None, None, pose=poses_from_se3(v_curr, isocenter_pose))
            score = ncc_batch(criterion, pred, img)
            score.mean().backward()
            opt_short.step()
            sch_s.step()
            with torch.no_grad():
                imp = score > best_mncc
                best_mncc = torch.where(imp, score, best_mncc)
                best_v = torch.where(imp[:, None], v_curr.detach(), best_v)

        short_mnccs = best_mncc.tolist()
        short_tres = (
            [float(evaluator(poses_from_se3(best_v[k : k + 1], isocenter_pose).cpu()).item()) for k in range(num_starts)]
            if evaluator is not None
            else None
        )
        chosen_start = select_best_candidate(best_mncc, min_improvement=min_improvement)
        v_init = best_v[chosen_start].detach().clone()
    else:
        # Memory-bounded serial short probing (used for high-res Ljubljana DSA).
        short_mnccs, best_vs, short_opts, short_ts, short_rs = [], [], [], [], []
        for k in range(num_starts):
            tk = v0[k, :3].detach().clone().view(1, 3).requires_grad_(True)
            rk = v0[k, 3:].detach().clone().view(1, 3).requires_grad_(True)
            ok = torch.optim.Adam(
                [{"params": [rk], "lr": lr_rot}, {"params": [tk], "lr": lr_trans_short}],
                maximize=True,
            )
            sk = torch.optim.lr_scheduler.StepLR(ok, step_size=max(1, short_steps // 4), gamma=0.9)
            bm = -1e9
            bv = v0[k].detach().clone()
            for _ in range(short_steps):
                ok.zero_grad(set_to_none=True)
                vc = torch.cat([tk, rk], dim=1)
                pred = drr(None, None, None, pose=poses_from_se3(vc, isocenter_pose))
                sc = ncc_batch(criterion, pred, img).mean()
                sc.backward()
                ok.step()
                sk.step()
                with torch.no_grad():
                    sv = float(sc.item())
                    if sv > bm:
                        bm = sv
                        bv = vc.detach().clone().squeeze(0)
            short_mnccs.append(bm)
            best_vs.append(bv)
            short_opts.append(ok)
            short_ts.append(tk)
            short_rs.append(rk)

        short_tres = (
            [float(evaluator(poses_from_se3(best_vs[k].unsqueeze(0), isocenter_pose).cpu()).item()) for k in range(num_starts)]
            if evaluator is not None
            else None
        )
        chosen_start = select_best_candidate(torch.tensor(short_mnccs, device=device), min_improvement=min_improvement)
        v_init = best_vs[chosen_start].detach().clone()
        opt_short = short_opts[chosen_start]
        trans_s = short_ts[chosen_start]
        rot_s = short_rs[chosen_start]

    # Long refinement with Adam state transfer and linear warmup.
    t_long = v_init[:3].clone().view(1, 3).requires_grad_(True)
    r_long = v_init[3:].clone().view(1, 3).requires_grad_(True)
    base_lrs = [lr_rot, lr_trans_long]
    opt_long = torch.optim.Adam(
        [{"params": [r_long], "lr": lr_rot}, {"params": [t_long], "lr": lr_trans_long}],
        maximize=True,
    )
    if opt_short is not None:
        src_slice = 0 if serial_short else chosen_start
        transfer_adam_state(opt_short, opt_long, rot_s, r_long, src_slice)
        transfer_adam_state(opt_short, opt_long, trans_s, t_long, src_slice)

    sch_long = torch.optim.lr_scheduler.StepLR(opt_long, step_size=max(1, long_steps // 4), gamma=0.9)
    best_long_mncc = -1e9
    best_long_v = v_init.view(1, 6).clone()

    for it in range(long_steps):
        opt_long.zero_grad(set_to_none=True)
        if warmup_steps > 0 and it < warmup_steps:
            scale = min(1.0, float(it + 1) / float(warmup_steps))
            for pg, base_lr in zip(opt_long.param_groups, base_lrs):
                pg["lr"] = float(base_lr) * scale

        v_curr = torch.cat([t_long, r_long], dim=1)
        pred = drr(None, None, None, pose=poses_from_se3(v_curr, isocenter_pose))
        score = ncc_batch(criterion, pred, img).mean()
        with torch.no_grad():
            sv = float(score.item())
            if sv > best_long_mncc:
                best_long_mncc = sv
                best_long_v = v_curr.detach().clone()
        score.backward()
        opt_long.step()
        if (it + 1) > warmup_steps:
            sch_long.step()

    final_pose = poses_from_se3(best_long_v, isocenter_pose)
    final_tre = float(evaluator(final_pose.cpu()).item()) if evaluator is not None else None
    return {
        "chosen_start": chosen_start,
        "init_tres": init_tres,
        "short_tres": short_tres,
        "short_mnccs": short_mnccs,
        "selected_short_tre": short_tres[chosen_start] if short_tres is not None else None,
        "final_se3": best_long_v.detach().cpu(),
        "final_pose": final_pose.cpu(),
        "final_mncc": best_long_mncc,
        "final_tre": final_tre,
    }
