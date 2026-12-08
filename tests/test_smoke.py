"""CPU smoke tests for core CPReg package components."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cpreg.calibration import RigidTransform, convert, poses_from_se3, rigid_from_se3vec, se3vec_from_rigid
from cpreg.models import CPRegK2Diagonal, CPRegK2FixedSigma, CPRegK2GMM
from cpreg.optimizer import (
    DEFAULT_SIGMA,
    extract_distribution_params,
    generate_candidates,
    select_best_candidate,
    transfer_adam_state,
)
from cpreg.probabilistic import mixture_diag_nll, mixture_entropy


def test_se3_roundtrip():
    vec = torch.tensor([[10.0, -25.0, 5.0, 0.1, -0.05, 0.2]])
    tf = rigid_from_se3vec(vec)
    iso = RigidTransform(torch.eye(3).unsqueeze(0), torch.tensor([[0.0, 0.0, 0.0]]))
    composed = poses_from_se3(vec, iso)
    recovered = se3vec_from_rigid(composed)
    assert torch.allclose(vec, recovered, atol=1e-4)


def test_models_forward_and_loss():
    x = torch.randn(2, 1, 256, 256)
    target = torch.randn(2, 6)

    m_gmm = CPRegK2GMM(residual_component1=True)
    logits, means, _ = m_gmm.forward_raw(x)
    dist = m_gmm(x)
    nll = -dist.log_prob(target).mean()
    ent, k_eff = mixture_entropy(logits)
    assert means.shape == (2, 2, 6)
    assert torch.isfinite(nll) and torch.isfinite(ent) and k_eff >= 1.0

    m_diag = CPRegK2Diagonal()
    l_d, mu_d, sig_d = m_diag.forward_raw(x)
    loss_d = mixture_diag_nll(l_d, mu_d, sig_d, target)
    assert mu_d.shape == (2, 2, 6)
    assert torch.isfinite(loss_d)

    m_fixed = CPRegK2FixedSigma()
    dist_f = m_fixed(x)
    assert torch.isfinite(-dist_f.log_prob(target).mean())


def test_candidate_strategies_and_selection():
    mu = torch.tensor([[1.0, 2.0, 3.0, 0.1, 0.0, 0.0], [5.0, 6.0, 7.0, 0.0, 0.2, 0.0]])
    pi = torch.tensor([0.99, 0.01])
    sigma = torch.tensor(DEFAULT_SIGMA)

    c_mix = generate_candidates("mixture", mu=mu, pi=pi, sigma=sigma, seed=42, n_starts=4)
    assert c_mix.shape == (4, 6)
    assert torch.allclose(c_mix[0], mu[0])
    assert torch.allclose(c_mix[2], mu[1])

    c_single = generate_candidates("single_component", mu=mu, pi=pi, sigma=sigma, seed=42, n_starts=4)
    assert c_single.shape == (4, 6)
    assert torch.allclose(c_single[0], mu[0])

    c_mm = generate_candidates("moment_matched", mu=mu, pi=pi, sigma=sigma, seed=42, n_starts=4)
    assert c_mm.shape == (4, 6)

    c_ss = generate_candidates("single_start", mu=mu, pi=pi, sigma=sigma, seed=42, n_starts=4)
    assert c_ss.shape == (1, 6)

    assert select_best_candidate(torch.tensor([0.700, 0.703, 0.650, 0.690]), min_improvement=0.005) == 0
    assert select_best_candidate(torch.tensor([0.700, 0.710, 0.650, 0.690]), min_improvement=0.005) == 1


def test_adam_momentum_transfer():
    t_s = torch.zeros((4, 3), requires_grad=True)
    opt_s = torch.optim.Adam([t_s], lr=1.0, maximize=True)
    loss = (t_s[2] ** 2).sum()
    loss.backward()
    opt_s.step()

    t_l = torch.zeros((1, 3), requires_grad=True)
    opt_l = torch.optim.Adam([t_l], lr=0.1, maximize=True)
    transfer_adam_state(opt_s, opt_l, t_s, t_l, idx=2)
    assert "exp_avg" in opt_l.state[t_l]
    assert opt_l.state[t_l]["exp_avg"].shape == (1, 3)


if __name__ == "__main__":
    test_se3_roundtrip()
    test_models_forward_and_loss()
    test_candidate_strategies_and_selection()
    test_adam_momentum_transfer()
    print("All CPReg smoke tests passed.")
