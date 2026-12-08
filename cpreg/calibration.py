"""Rigid-transform conversions shared across training, DRR rendering, and evaluation."""

__all__ = [
    "RigidTransform",
    "convert",
    "perspective_projection",
    "se3vec_from_rigid",
    "rigid_from_se3vec",
    "poses_from_se3",
]

from typing import Optional

import torch
from beartype import beartype
from diffdrr.utils import Transform3d
from diffdrr.utils import convert as convert_so3
from diffdrr.utils import se3_exp_map, se3_log_map
from jaxtyping import Float, jaxtyped


@beartype
class RigidTransform(Transform3d):
    """Wrapper of Transform3d supporting SO(3)/SE(3) conversions and inverse composition."""

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        R: Float[torch.Tensor, "..."],
        t: Float[torch.Tensor, "... 3"],
        parameterization: str = "matrix",
        convention: Optional[str] = None,
        device=None,
        dtype=torch.float32,
    ):
        if device is None and (R.device == t.device):
            device = R.device

        R = convert_so3(R, parameterization, "matrix", convention)
        if R.dim() == 2 and t.dim() == 1:
            R = R.unsqueeze(0)
            t = t.unsqueeze(0)
        assert (batch_size := len(R)) == len(t), "R and t need the same batch size"

        matrix = torch.zeros(batch_size, 4, 4, device=device, dtype=dtype)
        matrix[..., :3, :3] = R.transpose(-1, -2)
        matrix[..., 3, :3] = t
        matrix[..., 3, 3] = 1

        super().__init__(matrix=matrix, device=device, dtype=dtype)

    def get_rotation(self, parameterization=None, convention=None):
        R = self.get_matrix()[..., :3, :3].transpose(-1, -2)
        if parameterization is not None:
            R = convert_so3(R, "matrix", parameterization, None, convention)
        return R

    def get_translation(self):
        return self.get_matrix()[..., 3, :3]

    def inverse(self):
        """Closed-form inverse for rigid transforms."""
        R = self.get_rotation().transpose(-1, -2)
        t = self.get_translation()
        t = -torch.einsum("bij,bj->bi", R, t)
        return RigidTransform(R, t, device=self.device, dtype=self.dtype)

    def compose(self, other):
        T = super().compose(other)
        R = T.get_matrix()[..., :3, :3].transpose(-1, -2)
        t = T.get_matrix()[..., 3, :3]
        return RigidTransform(R, t, device=self.device, dtype=self.dtype)

    def clone(self):
        R = self.get_matrix()[..., :3, :3].transpose(-1, -2).clone()
        t = self.get_matrix()[..., 3, :3].clone()
        return RigidTransform(R, t, device=self.device, dtype=self.dtype)

    def get_se3_log(self):
        return se3_log_map(self.get_matrix())


def convert(
    transform,
    input_parameterization,
    output_parameterization,
    input_convention=None,
    output_convention=None,
):
    """Convert between SE(3) representations."""
    if input_parameterization == "se3_log_map":
        transform = torch.concat([transform[1], transform[0]], axis=-1)
        matrix = se3_exp_map(transform).transpose(-1, -2)
        transform = RigidTransform(
            R=matrix[..., :3, :3],
            t=matrix[..., :3, 3],
            device=matrix.device,
            dtype=matrix.dtype,
        )
    elif input_parameterization == "se3_exp_map":
        pass
    else:
        transform = RigidTransform(
            R=transform[0],
            t=transform[1],
            parameterization=input_parameterization,
            convention=input_convention,
        )

    if output_parameterization == "se3_exp_map":
        return transform
    if output_parameterization == "se3_log_map":
        se3_log = transform.get_se3_log()
        return se3_log[..., 3:], se3_log[..., :3]
    return (
        transform.get_rotation(output_parameterization, output_convention),
        transform.get_translation(),
    )


def se3vec_from_rigid(offset: RigidTransform) -> torch.Tensor:
    """Convert RigidTransform to 6D se(3) log vector [t(3), r(3)]."""
    return offset.get_se3_log()


def rigid_from_se3vec(v_se3: torch.Tensor) -> RigidTransform:
    """Convert 6D se(3) log vector [t(3), r(3)] to RigidTransform."""
    if v_se3.shape[-1] != 6:
        raise ValueError(f"Expected last dim = 6, got {tuple(v_se3.shape)}")
    return convert([v_se3[..., 3:], v_se3[..., :3]], "se3_log_map", "se3_exp_map")


def poses_from_se3(v_k6: torch.Tensor, isocenter_pose: RigidTransform) -> RigidTransform:
    """Compose isocenter pose with se(3) relative offset."""
    return isocenter_pose.compose(rigid_from_se3vec(v_k6))


@jaxtyped(typechecker=beartype)
def perspective_projection(
    extrinsic: RigidTransform,
    intrinsic: Float[torch.Tensor, "3 3"],
    x: Float[torch.Tensor, "b n 3"],
) -> Float[torch.Tensor, "b n 2"]:
    """Project 3D world-space landmarks onto the 2D detector plane."""
    x = extrinsic.transform_points(x)
    x = torch.einsum("ij, bnj -> bni", intrinsic, x)
    z = x[..., -1].unsqueeze(-1).clone()
    x = x / z
    return x[..., :2]
