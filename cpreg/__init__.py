"""CPReg: Conditional Pose Proposal Coverage for Robust 2D-3D Medical Registration."""

from .calibration import (
    RigidTransform,
    convert,
    perspective_projection,
    poses_from_se3,
    rigid_from_se3vec,
    se3vec_from_rigid,
)
from .models import (
    CPRegK2Diagonal,
    CPRegK2FixedSigma,
    CPRegK2GMM,
    load_checkpoint_model,
)
from .optimizer import (
    SamplingStrategy,
    generate_candidates,
    ncc_batch,
    run_multistart_registration,
    transfer_adam_state,
)

__all__ = [
    "RigidTransform",
    "convert",
    "perspective_projection",
    "poses_from_se3",
    "rigid_from_se3vec",
    "se3vec_from_rigid",
    "CPRegK2GMM",
    "CPRegK2Diagonal",
    "CPRegK2FixedSigma",
    "load_checkpoint_model",
    "SamplingStrategy",
    "generate_candidates",
    "ncc_batch",
    "run_multistart_registration",
    "transfer_adam_state",
]
