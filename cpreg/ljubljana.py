"""Ljubljana 2D-3D DSA dataset loading, DRR setup, and landmark error evaluation."""

__all__ = [
    "LjubljanaDataset",
    "get_random_offset",
    "Evaluator",
    "Transforms",
    "load_ljubljana_specimen",
]

from pathlib import Path
from typing import Optional, Union

import h5py
import numpy as np
import torch
from beartype import beartype
from diffdrr.drr import DRR
from diffdrr.utils import parse_intrinsic_matrix
from torch.nn.functional import pad
from torchvision.transforms import Compose, Lambda, Normalize, Resize

from .calibration import RigidTransform, convert, perspective_projection


@beartype
class LjubljanaDataset(torch.utils.data.Dataset):
    """PyTorch dataset wrapper for the Ljubljana 2D-3D DSA vascular benchmark."""

    def __init__(
        self,
        view: str,
        filename: Optional[Union[str, Path]] = None,
        preprocess: bool = True,
    ):
        if filename is None:
            raise ValueError("Ljubljana HDF5 path must be provided via --dataset_path.")
        self.view = view
        self.preprocess = preprocess
        self.f = h5py.File(filename, "r")
        self.flip_xz = RigidTransform(
            torch.tensor([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.zeros(3),
        )

    def __len__(self):
        return 10

    def __iter__(self):
        return iter(self[idx] for idx in range(len(self)))

    def __getitem__(self, idx):
        subj_id = idx + 1
        extrinsic = torch.from_numpy(self.f[f"subject{subj_id:02d}/proj-{self.view}/extrinsic"][:])
        extrinsic = RigidTransform(extrinsic[..., :3, :3], extrinsic[:3, 3])
        intrinsic = torch.from_numpy(self.f[f"subject{subj_id:02d}/proj-{self.view}/intrinsic"][:])

        delx = self.f[f"subject{subj_id:02d}/proj-{self.view}/col-spacing"][()]
        dely = self.f[f"subject{subj_id:02d}/proj-{self.view}/row-spacing"][()]

        img = torch.from_numpy(self.f[f"subject{subj_id:02d}/proj-{self.view}/pixels"][:])
        if self.preprocess:
            img = img + 1
            img = img.max().log() - img.log()
        height, width = img.shape
        img = img.unsqueeze(0).unsqueeze(0)

        focal_len, x0, y0 = parse_intrinsic_matrix(intrinsic, height, width, dely, delx)
        translate = RigidTransform(torch.eye(3), torch.tensor([-focal_len / 2, 0.0, 0.0]))
        pose = translate.compose(self.flip_xz).compose(extrinsic.inverse())

        volume = self.f[f"subject{subj_id:02d}/volume/pixels"][:]
        spacing = self.f[f"subject{subj_id:02d}/volume/spacing"][:]

        isocenter_rot = torch.tensor([[torch.pi / 2, 0.0, -torch.pi / 2]])
        isocenter_xyz = torch.tensor(volume.shape) * spacing / 2
        isocenter_pose = RigidTransform(
            isocenter_rot, isocenter_xyz.unsqueeze(0), "euler_angles", "ZYX"
        )
        return (
            volume,
            spacing,
            focal_len,
            height,
            width,
            delx,
            dely,
            x0,
            y0,
            img,
            pose,
            isocenter_pose,
        )


@beartype
def get_random_offset(view: str, batch_size: int, device) -> RigidTransform:
    """Sample training offsets on se(3) for AP or LAT Ljubljana views."""
    if view == "ap":
        t1 = torch.distributions.Normal(-6, 30).sample((batch_size,))
        t2 = torch.distributions.Normal(175, 30).sample((batch_size,))
        t3 = torch.distributions.Normal(-5, 30).sample((batch_size,))
        r1 = torch.distributions.Normal(0, 0.1).sample((batch_size,))
        r2 = torch.distributions.Normal(0, 0.1).sample((batch_size,))
        r3 = torch.distributions.Normal(-0.15, 0.25).sample((batch_size,))
    elif view == "lat":
        t1 = torch.distributions.Normal(75, 30).sample((batch_size,))
        t2 = torch.distributions.Normal(-80, 30).sample((batch_size,))
        t3 = torch.distributions.Normal(-5, 30).sample((batch_size,))
        r1 = torch.distributions.Normal(0, 0.1).sample((batch_size,))
        r2 = torch.distributions.Normal(0, 0.05).sample((batch_size,))
        r3 = torch.distributions.Normal(1.55, 0.05).sample((batch_size,))
    else:
        raise ValueError(f"view must be 'ap' or 'lat', not '{view}'")

    log_r = torch.stack([r1, r2, r3], dim=1).to(device)
    log_t = torch.stack([t1, t2, t3], dim=1).to(device)
    return convert([log_r, log_t], "se3_log_map", "se3_exp_map")


class Evaluator:
    """Compute mean vascular fiducial TRE (mm) on Ljubljana projections."""

    def __init__(self, subject: LjubljanaDataset, idx: int):
        _, _, focal_len, _, _, _, _, _, _, _, gt_pose, _ = subject[idx]
        self.focal_len = focal_len
        intrinsic = subject.f[f"subject{idx + 1:02d}/proj-{subject.view}/intrinsic"][:]
        self.intrinsic = torch.from_numpy(intrinsic)
        self.intrinsic_inv = self.intrinsic.inverse()
        self.translate = RigidTransform(torch.eye(3), torch.tensor([-self.focal_len / 2, 0.0, 0.0]))
        self.flip_xz = subject.flip_xz
        self.points = torch.from_numpy(subject.f[f"subject{idx + 1:02d}/points"][:]).unsqueeze(0)
        self.true_projected_fiducials = self.project(gt_pose)

    def project(self, pose: RigidTransform):
        extrinsic = pose.inverse().compose(self.translate).compose(self.flip_xz)
        x = perspective_projection(extrinsic, self.intrinsic, self.points)
        x = self.focal_len * torch.einsum(
            "ij, bnj -> bni",
            self.intrinsic_inv,
            pad(x, (0, 1), value=1),
        )
        extrinsic = self.flip_xz.inverse().compose(self.translate.inverse()).compose(pose)
        return extrinsic.transform_points(x)

    def __call__(self, pose: RigidTransform):
        pred_projected_fiducials = self.project(pose)
        return (self.true_projected_fiducials - pred_projected_fiducials).norm(dim=-1).mean() * 0.154


class Transforms:
    def __init__(self, height: int, width: int, eps: float = 1e-6):
        self.transforms = Compose(
            [
                Lambda(lambda x: (x - x.min()) / (x.max() - x.min() + eps)),
                Resize((height, width), antialias=True),
                Normalize(mean=0.0774, std=0.0569),
            ]
        )

    def __call__(self, x):
        return self.transforms(x)


def load_ljubljana_specimen(
    subject_id: int,
    view: str,
    device: torch.device,
    dataset_path: str,
    subsample: int = 8,
    bone_attenuation_multiplier: float = 2.5,
):
    """Instantiate Ljubljana dataset, subsampled DRR renderer, and normalization transform."""
    subject = LjubljanaDataset(view, filename=dataset_path)
    volume, spacing, focal_len, height, width, delx, dely, x0, y0, img, pose, isocenter_pose = subject[subject_id]
    volume = torch.from_numpy(volume.copy()).float() if isinstance(volume, np.ndarray) else volume.clone().float()
    volume[volume < 500] = 0.0

    height_sub = height // subsample
    width_sub = width // subsample
    delx_sub = delx * subsample
    dely_sub = dely * subsample
    drr = DRR(
        volume,
        spacing,
        focal_len / 2,
        height_sub,
        delx_sub,
        width_sub,
        dely_sub,
        x0,
        y0,
        reverse_x_axis=True,
    ).to(device)
    drr.set_bone_attenuation_multiplier(bone_attenuation_multiplier)
    transforms = Transforms(height_sub, width_sub)
    img_gt = transforms(img).to(device)
    return subject, isocenter_pose.to(device), drr, transforms, img_gt, pose.to(device)
