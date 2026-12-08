"""Gaussian mixture utilities, NLL objectives, and regularizers on se(3)."""

import math
import torch
import torch.nn.functional as F
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal


def build_gmm_distribution(
    weights_logits: torch.Tensor,
    means: torch.Tensor,
    cholesky_params: torch.Tensor,
    se3_dim: int = 6,
) -> MixtureSameFamily:
    """Build a K-component MultivariateNormal mixture with Cholesky scale_tril."""
    batch_size, n_components = weights_logits.shape
    device = weights_logits.device
    mixture_dist = Categorical(logits=weights_logits)

    scale_tril = torch.zeros(batch_size, n_components, se3_dim, se3_dim, device=device, dtype=means.dtype)
    tril_indices = torch.tril_indices(se3_dim, se3_dim, offset=0, device=device)
    if tril_indices[0].shape[0] != cholesky_params.shape[-1]:
        raise ValueError(
            f"Expected {tril_indices[0].shape[0]} Cholesky parameters for se3_dim={se3_dim}, "
            f"got {cholesky_params.shape[-1]}"
        )
    scale_tril[..., tril_indices[0], tril_indices[1]] = cholesky_params
    diag = torch.diagonal(scale_tril, dim1=-2, dim2=-1)
    scale_tril = torch.diagonal_scatter(scale_tril, F.softplus(diag) + 1e-6, dim1=-2, dim2=-1)

    component_dist = MultivariateNormal(loc=means, scale_tril=scale_tril)
    return MixtureSameFamily(mixture_dist, component_dist)


def mixture_diag_nll(
    logits: torch.Tensor,
    means: torch.Tensor,
    sigma_diag: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Negative log-likelihood of a diagonal-covariance Gaussian mixture."""
    log_pi = F.log_softmax(logits, dim=-1)
    diff = (target[:, None, :] - means) / (sigma_diag + 1e-12)
    log_p = -0.5 * (diff.square() + 2.0 * torch.log(sigma_diag + 1e-12) + math.log(2.0 * math.pi)).sum(dim=-1)
    return (-torch.logsumexp(log_pi + log_p, dim=-1)).mean()


def mixture_entropy(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean component entropy H(pi) and effective component count exp(H)."""
    pi = F.softmax(logits, dim=-1)
    h = -(pi * torch.log(pi + 1e-12)).sum(dim=-1)
    return h.mean(), torch.exp(h.detach()).mean()
