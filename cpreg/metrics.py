"""Image-similarity and SE(3) geodesic error metrics."""

__all__ = [
    "NormalizedCrossCorrelation",
    "MultiscaleNormalizedCrossCorrelation",
    "GradientNormalizedCrossCorrelation",
    "GeodesicSO3",
    "GeodesicTranslation",
    "GeodesicSE3",
    "DoubleGeodesic",
]

import torch
from beartype import beartype
from diffdrr.metrics import (
    GradientNormalizedCrossCorrelation2d,
    MultiscaleNormalizedCrossCorrelation2d,
    NormalizedCrossCorrelation2d,
)
from diffdrr.utils import so3_log_map
from jaxtyping import Float, jaxtyped
from torchmetrics import Metric

from .calibration import RigidTransform


class CustomMetric(Metric):
    is_differentiable: True

    def __init__(self, LossClass, **kwargs):
        super().__init__()
        self.lossfn = LossClass(**kwargs)
        self.add_state("loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds, target):
        self.loss += self.lossfn(preds, target).sum()
        self.count += len(preds)

    def compute(self):
        return self.loss.float() / self.count


class NormalizedCrossCorrelation(CustomMetric):
    higher_is_better: True

    def __init__(self, patch_size=None):
        super().__init__(NormalizedCrossCorrelation2d, patch_size=patch_size)


class MultiscaleNormalizedCrossCorrelation(CustomMetric):
    higher_is_better: True

    def __init__(self, patch_sizes, patch_weights):
        super().__init__(
            MultiscaleNormalizedCrossCorrelation2d,
            patch_sizes=patch_sizes,
            patch_weights=patch_weights,
        )


class GradientNormalizedCrossCorrelation(CustomMetric):
    higher_is_better: True

    def __init__(self, patch_size=None):
        super().__init__(GradientNormalizedCrossCorrelation2d, patch_size=patch_size)


class GeodesicSO3(torch.nn.Module):
    """Angular distance between two rotations on SO(3)."""

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pose_1: RigidTransform,
        pose_2: RigidTransform,
    ) -> Float[torch.Tensor, "b"]:
        r1 = pose_1.get_rotation()
        r2 = pose_2.get_rotation()
        rdiff = r1 @ r2.transpose(-1, -2)
        return so3_log_map(rdiff).norm(dim=-1)


class GeodesicTranslation(torch.nn.Module):
    """Euclidean distance between translation vectors."""

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pose_1: RigidTransform,
        pose_2: RigidTransform,
    ) -> Float[torch.Tensor, "b"]:
        return (pose_1.get_translation() - pose_2.get_translation()).norm(dim=1)


class GeodesicSE3(torch.nn.Module):
    """Geodesic distance in se(3) log-space."""

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pose_1: RigidTransform,
        pose_2: RigidTransform,
    ) -> Float[torch.Tensor, "b"]:
        return pose_2.compose(pose_1.inverse()).get_se3_log().norm(dim=1)


@beartype
class DoubleGeodesic(torch.nn.Module):
    """Combined rotational (SDR-scaled) and translational geodesic metric."""

    def __init__(self, sdr: float, eps: float = 1e-4):
        super().__init__()
        self.sdr = sdr
        self.eps = eps
        self.rotation = GeodesicSO3()
        self.translation = GeodesicTranslation()

    @jaxtyped(typechecker=beartype)
    def forward(self, pose_1: RigidTransform, pose_2: RigidTransform):
        angular_geodesic = self.sdr * self.rotation(pose_1, pose_2)
        translation_geodesic = self.translation(pose_1, pose_2)
        double_geodesic = (angular_geodesic.square() + translation_geodesic.square() + self.eps).sqrt()
        return angular_geodesic, translation_geodesic, double_geodesic
