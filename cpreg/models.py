"""Conditional pose proposal networks for CPReg (DeepFluoro and Ljubljana)."""

from pathlib import Path
from typing import Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

from .probabilistic import build_gmm_distribution


class CPRegK2GMM(nn.Module):
    """Two-component conditional GMM on se(3) predicting weights, means, and Cholesky scale_tril."""

    def __init__(
        self,
        model_name: str = "resnet18",
        n_components: int = 2,
        pretrained: bool = False,
        norm_layer: str = "groupnorm",
        residual_component1: bool = True,
        fixed_sigma_diag: Tuple[float, ...] = (70.0, 90.0, 50.0, 0.2, 0.1, 0.25),
    ):
        super().__init__()
        self.n_components = int(n_components)
        self.se3_dim = 6
        self.residual_component1 = bool(residual_component1)
        self.cholesky_params_dim = self.se3_dim * (self.se3_dim + 1) // 2  # 21
        self.total_params_per_component = 1 + self.se3_dim + self.cholesky_params_dim  # 28

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=1,
            norm_layer=norm_layer,
        )
        with torch.no_grad():
            out_dim = self.backbone(torch.zeros(1, 1, 256, 256)).shape[-1]

        self.gmm_head = nn.Linear(out_dim, self.n_components * self.total_params_per_component)
        fixed_sigma = torch.as_tensor(fixed_sigma_diag, dtype=torch.float32)
        if fixed_sigma.numel() != self.se3_dim:
            raise ValueError(f"fixed_sigma_diag must have length {self.se3_dim}")
        self.register_buffer("fixed_sigma_diag", fixed_sigma)
        self.register_buffer("fixed_scale_tril", torch.diag(fixed_sigma).contiguous())

    def forward_raw(self, x: torch.Tensor):
        feat = self.backbone(x)
        params = self.gmm_head(feat).view(-1, self.n_components, self.total_params_per_component)
        logits = params[..., 0]
        means = params[..., 1 : 1 + self.se3_dim]
        if self.residual_component1 and self.n_components >= 2:
            c0 = means[:, :1, :]
            rest = [c0] + [c0 + means[:, k : k + 1, :] for k in range(1, self.n_components)]
            means = torch.cat(rest, dim=1)
        chol_params = params[..., 1 + self.se3_dim :]
        return logits, means, chol_params

    def forward(self, x: torch.Tensor) -> MixtureSameFamily:
        logits, means, chol_params = self.forward_raw(x)
        if self.n_components == 1:
            mix = Categorical(logits=logits)
            L = self.fixed_scale_tril.view(1, 1, 6, 6).expand(means.shape[0], 1, 6, 6)
            return MixtureSameFamily(mix, MultivariateNormal(loc=means, scale_tril=L))
        return build_gmm_distribution(logits, means, chol_params, self.se3_dim)


class CPRegK2Diagonal(nn.Module):
    """Constrained K=2 diagonal-covariance conditional proposal network (13 params/component)."""

    def __init__(
        self,
        model_name: str = "resnet18",
        n_components: int = 2,
        pretrained: bool = False,
        norm_layer: str = "groupnorm",
        min_sigma: Tuple[float, ...] = (30.0, 40.0, 25.0, 0.08, 0.05, 0.10),
        max_sigma: Tuple[float, ...] = (100.0, 120.0, 80.0, 0.30, 0.20, 0.40),
    ):
        super().__init__()
        self.n_components = int(n_components)
        self.se3_dim = 6
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=1,
            norm_layer=norm_layer,
        )
        with torch.no_grad():
            out_dim = self.backbone(torch.zeros(1, 1, 256, 256)).shape[-1]
        self.head = nn.Linear(out_dim, self.n_components * 13)
        self.register_buffer("min_sigma", torch.as_tensor(min_sigma, dtype=torch.float32))
        self.register_buffer("max_sigma", torch.as_tensor(max_sigma, dtype=torch.float32))

    def forward_raw(self, x: torch.Tensor):
        z = self.head(self.backbone(x)).view(-1, self.n_components, 13)
        logits = z[..., 0]
        means = z[..., 1:7]
        sigma = self.min_sigma + F.softplus(z[..., 7:])
        sigma = torch.minimum(sigma, self.max_sigma)
        return logits, means, sigma

    def forward(self, x: torch.Tensor) -> MixtureSameFamily:
        logits, means, sigma = self.forward_raw(x)
        mix = Categorical(logits=logits)
        return MixtureSameFamily(mix, MultivariateNormal(loc=means, scale_tril=torch.diag_embed(sigma)))


class CPRegK2FixedSigma(nn.Module):
    """Fixed-diagonal-covariance K-component proposal network used for Ljubljana DSA."""

    def __init__(
        self,
        model_name: str = "resnet18",
        n_components: int = 2,
        pretrained: bool = False,
        norm_layer: str = "groupnorm",
        fixed_sigma_diag: Tuple[float, ...] = (30.0, 30.0, 30.0, 0.1, 0.1, 0.25),
    ):
        super().__init__()
        self.n_components = int(n_components)
        self.se3_dim = 6
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=1,
            norm_layer=norm_layer,
        )
        with torch.no_grad():
            out_dim = self.backbone(torch.zeros(1, 1, 256, 256)).shape[-1]
        self.head = nn.Linear(out_dim, self.n_components * 7)
        diag = torch.as_tensor(fixed_sigma_diag, dtype=torch.float32)
        self.register_buffer("fixed_sigma_diag", diag)
        self.register_buffer("fixed_scale_tril", torch.diag(diag))

    def forward_raw(self, x: torch.Tensor):
        out = self.head(self.backbone(x)).view(-1, self.n_components, 7)
        means = out[..., :6]
        logits = out[..., 6]
        return logits, means

    def forward(self, x: torch.Tensor) -> MixtureSameFamily:
        logits, means = self.forward_raw(x)
        B = means.shape[0]
        mix = Categorical(logits=logits)
        L = self.fixed_scale_tril.view(1, 1, 6, 6).expand(B, self.n_components, 6, 6)
        return MixtureSameFamily(mix, MultivariateNormal(loc=means, scale_tril=L))


def load_checkpoint_model(
    ckpt_path: str | Path,
    device: torch.device,
    residual_component1: bool | None = None,
):
    """Auto-detect CPReg model type from checkpoint state_dict and load weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model_name = ckpt.get("model_name", "resnet18") if isinstance(ckpt, dict) else "resnet18"
    norm_layer = ckpt.get("norm_layer", "groupnorm") if isinstance(ckpt, dict) else "groupnorm"
    n_comp = int(ckpt.get("n_components", 2)) if isinstance(ckpt, dict) else 2

    if "gmm_head.weight" in state:
        res_flag = bool(ckpt.get("residual_component1", True)) if residual_component1 is None else residual_component1
        fixed_sigma = ckpt.get("fixed_sigma_diag", (70.0, 90.0, 50.0, 0.2, 0.1, 0.25))
        model = CPRegK2GMM(
            model_name=model_name,
            n_components=n_comp,
            norm_layer=norm_layer,
            residual_component1=res_flag,
            fixed_sigma_diag=tuple(fixed_sigma),
        )
    elif "head.weight" in state and state["head.weight"].shape[0] == n_comp * 13:
        min_s = ckpt.get("min_sigma_diag", (30.0, 40.0, 25.0, 0.08, 0.05, 0.10))
        max_s = ckpt.get("max_sigma_diag", (100.0, 120.0, 80.0, 0.30, 0.20, 0.40))
        model = CPRegK2Diagonal(
            model_name=model_name,
            n_components=n_comp,
            norm_layer=norm_layer,
            min_sigma=tuple(min_s),
            max_sigma=tuple(max_s),
        )
    elif "head.weight" in state and state["head.weight"].shape[0] == n_comp * 7:
        fixed_sigma = ckpt.get("fixed_sigma_diag", (30.0, 30.0, 30.0, 0.1, 0.1, 0.25))
        model = CPRegK2FixedSigma(
            model_name=model_name,
            n_components=n_comp,
            norm_layer=norm_layer,
            fixed_sigma_diag=tuple(fixed_sigma),
        )
    else:
        raise ValueError(f"Unrecognized CPReg checkpoint keys in {ckpt_path}")

    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"fixed_sigma_diag", "fixed_scale_tril"}
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"Checkpoint key mismatch for {ckpt_path}: missing={missing}, unexpected={unexpected}")

    return model.to(device).eval(), ckpt
