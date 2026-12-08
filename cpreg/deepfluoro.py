"""DeepFluoro dataset loading, DRR setup, preprocessing, and landmark TRE evaluation."""

__all__ = [
    "DeepFluoroDataset",
    "convert_deepfluoro_to_diffdrr",
    "convert_diffdrr_to_deepfluoro",
    "Evaluator",
    "preprocess",
    "get_random_offset",
    "Transforms",
    "load_deepfluoro_specimen",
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
from torchvision.transforms.functional import center_crop, gaussian_blur

from .calibration import RigidTransform, convert, perspective_projection

SPECIMEN_IDS = ["17-1882", "18-1109", "18-0725", "18-2799", "18-2800", "17-1905"]


@beartype
class DeepFluoroDataset(torch.utils.data.Dataset):
    """PyTorch dataset wrapper for the DeepFluoro pelvic X-ray benchmark."""

    def __init__(
        self,
        id_number: int,
        filename: Optional[Union[str, Path]] = None,
        preprocess: bool = True,
    ):
        (
            self.specimen,
            self.projections,
            self.volume,
            self.spacing,
            self.lps2volume,
            self.intrinsic,
            self.extrinsic,
            self.focal_len,
            self.x0,
            self.y0,
        ) = load_deepfluoro_dataset(id_number, filename)
        self.preprocess = preprocess

        isocenter_rot = torch.tensor([[torch.pi / 2, 0.0, -torch.pi / 2]])
        isocenter_xyz = torch.tensor(self.volume.shape) * self.spacing / 2
        self.isocenter_pose = RigidTransform(
            isocenter_rot, isocenter_xyz.unsqueeze(0), "euler_angles", "ZYX"
        )
        self.fiducials = get_3d_fiducials(self.specimen)

        self.flip_xz = RigidTransform(
            torch.tensor([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.zeros(3),
        )
        self.translate = RigidTransform(
            torch.eye(3),
            torch.tensor([-self.focal_len / 2, 0.0, 0.0]),
        )
        self.flip_180 = RigidTransform(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
            torch.zeros(3),
        )

    def __len__(self):
        return len(self.projections)

    def __iter__(self):
        return iter(self[idx] for idx in range(len(self)))

    def __getitem__(self, idx):
        projection = self.projections[f"{idx:03d}"]
        img = torch.from_numpy(projection["image/pixels"][:])
        world2volume = torch.from_numpy(projection["gt-poses/cam-to-pelvis-vol"][:])
        world2volume = RigidTransform(world2volume[:3, :3], world2volume[:3, 3])
        pose = convert_deepfluoro_to_diffdrr(self, world2volume)

        if self._rot_180_for_up(idx):
            img = torch.rot90(img, k=2)
            pose = self.flip_180.compose(pose)

        img = img.unsqueeze(0).unsqueeze(0)
        if self.preprocess:
            img = preprocess(img)
        return img, pose

    def get_2d_fiducials(self, idx, pose):
        _, true_pose = self.__getitem__(idx)
        extrinsic_true = (
            self.lps2volume.inverse()
            .compose(true_pose.inverse())
            .compose(self.translate)
            .compose(self.flip_xz)
        )
        true_fiducials = perspective_projection(extrinsic_true, self.intrinsic, self.fiducials)

        extrinsic_pred = (
            self.lps2volume.inverse()
            .compose(pose.cpu().inverse())
            .compose(self.translate)
            .compose(self.flip_xz)
        )
        pred_fiducials = perspective_projection(extrinsic_pred, self.intrinsic, self.fiducials)

        if self.preprocess:
            true_fiducials -= 50
            pred_fiducials -= 50
        return true_fiducials, pred_fiducials

    def _rot_180_for_up(self, idx):
        return self.projections[f"{idx:03d}"]["rot-180-for-up"][()]


def convert_deepfluoro_to_diffdrr(specimen, pose: RigidTransform):
    return (
        specimen.translate.compose(specimen.flip_xz)
        .compose(specimen.extrinsic.inverse())
        .compose(pose)
        .compose(specimen.lps2volume.inverse())
    )


def convert_diffdrr_to_deepfluoro(specimen, pose: RigidTransform):
    return (
        specimen.lps2volume.inverse()
        .compose(pose.inverse())
        .compose(specimen.translate)
        .compose(specimen.flip_xz)
    )


class Evaluator:
    """Compute mean projection target registration error (mm) against ground-truth landmarks."""

    def __init__(self, specimen, idx):
        self.translate = specimen.translate
        self.flip_xz = specimen.flip_xz
        self.intrinsic = specimen.intrinsic
        self.intrinsic_inv = specimen.intrinsic.inverse()
        self.specimen = specimen
        self.fiducials = specimen.fiducials
        gt_pose = specimen[idx][1]
        self.true_projected_fiducials = self.project(gt_pose)

    def project(self, pose):
        extrinsic = convert_diffdrr_to_deepfluoro(self.specimen, pose)
        x = perspective_projection(extrinsic, self.intrinsic, self.fiducials)
        x = -self.specimen.focal_len * torch.einsum(
            "ij, bnj -> bni",
            self.intrinsic_inv,
            pad(x, (0, 1), value=1),
        )
        extrinsic = self.flip_xz.inverse().compose(self.translate.inverse()).compose(pose)
        return extrinsic.transform_points(x)

    def __call__(self, pose):
        pred_projected_fiducials = self.project(pose)
        return (self.true_projected_fiducials - pred_projected_fiducials).norm(dim=-1).mean() * 0.194


def load_deepfluoro_dataset(id_number, filename):
    if filename is None:
        raise ValueError("DeepFluoro HDF5 path must be provided via --dataset_path.")
    f = h5py.File(filename, "r")
    intrinsic, extrinsic, num_cols, num_rows, proj_col_spacing, proj_row_spacing = parse_proj_params(f)
    focal_len, x0, y0 = parse_intrinsic_matrix(
        intrinsic, num_rows, num_cols, proj_row_spacing, proj_col_spacing
    )
    assert id_number in {1, 2, 3, 4, 5, 6}, f"Specimen ID must be in 1..6, got {id_number}"
    specimen = f[SPECIMEN_IDS[id_number - 1]]
    projections = specimen["projections"]
    volume, spacing, lps2volume = parse_volume(specimen)
    return specimen, projections, volume, spacing, lps2volume, intrinsic, extrinsic, focal_len, x0, y0


def parse_volume(specimen):
    spacing = specimen["vol/spacing"][:].flatten()
    volume = specimen["vol/pixels"][:].astype(np.float32)
    volume = np.swapaxes(volume, 0, 2)[::-1].copy()
    origin = torch.from_numpy(specimen["vol/origin"][:].flatten())
    lps2volume = RigidTransform(torch.eye(3), origin)
    return volume, spacing, lps2volume


def parse_proj_params(f):
    proj_params = f["proj-params"]
    extrinsic = torch.from_numpy(proj_params["extrinsic"][:])
    extrinsic = RigidTransform(extrinsic[..., :3, :3], extrinsic[:3, 3])
    intrinsic = torch.from_numpy(proj_params["intrinsic"][:])
    num_cols = float(proj_params["num-cols"][()])
    num_rows = float(proj_params["num-rows"][()])
    proj_col_spacing = float(proj_params["pixel-col-spacing"][()])
    proj_row_spacing = float(proj_params["pixel-row-spacing"][()])
    return intrinsic, extrinsic, num_cols, num_rows, proj_col_spacing, proj_row_spacing


def get_3d_fiducials(specimen):
    fiducials = [torch.from_numpy(specimen["vol-landmarks"][lm][:]) for lm in specimen["vol-landmarks"]]
    return torch.stack(fiducials, dim=0).permute(2, 0, 1)


def preprocess(img, initial_energy=torch.tensor(65487.0)):
    img = center_crop(img, (1436, 1436))
    img = gaussian_blur(img, (5, 5), sigma=1.0)
    img = initial_energy.log() - img.log()
    return (img - img.min()) / (img.max() - img.min())


@beartype
def get_random_offset(batch_size: int, device) -> RigidTransform:
    """Sample training poses around the specimen isocenter on se(3)."""
    r1 = torch.distributions.Normal(0, 0.2).sample((batch_size,))
    r2 = torch.distributions.Normal(0, 0.1).sample((batch_size,))
    r3 = torch.distributions.Normal(0, 0.25).sample((batch_size,))
    t1 = torch.distributions.Normal(10, 70).sample((batch_size,))
    t2 = torch.distributions.Normal(250, 90).sample((batch_size,))
    t3 = torch.distributions.Normal(5, 50).sample((batch_size,))
    log_r = torch.stack([r1, r2, r3], dim=1).to(device)
    log_t = torch.stack([t1, t2, t3], dim=1).to(device)
    return convert([log_r, log_t], "se3_log_map", "se3_exp_map")


class Transforms:
    def __init__(self, size: int, eps: float = 1e-6):
        self.transforms = Compose(
            [
                Lambda(lambda x: (x - x.min()) / (x.max() - x.min() + eps)),
                Resize((size, size), antialias=True),
                Normalize(mean=0.3080, std=0.1494),
            ]
        )

    def __call__(self, x):
        return self.transforms(x)


def load_deepfluoro_specimen(
    id_number: int,
    height: int,
    device: torch.device,
    dataset_path: str,
    bone_attenuation_multiplier: float = 2.5,
):
    """Instantiate DeepFluoro dataset, DRR renderer, and normalization transform."""
    specimen = DeepFluoroDataset(id_number, filename=dataset_path)
    isocenter_pose = specimen.isocenter_pose.to(device)
    subsample = (1536 - 100) / height
    delx = 0.194 * subsample
    drr = DRR(
        specimen.volume,
        specimen.spacing,
        specimen.focal_len / 2,
        height,
        delx,
        x0=specimen.x0,
        y0=specimen.y0,
        reverse_x_axis=True,
    ).to(device)
    drr.set_bone_attenuation_multiplier(bone_attenuation_multiplier)
    return specimen, isocenter_pose, drr, Transforms(height)
