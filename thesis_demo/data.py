from pathlib import Path

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from .gt_gaussians import GTGaussians, visible_mask

# Validation loaders, in order: held-out views of the training scene, the disjoint scene.
VAL_TAGS = ("heldout", "valscene")


class RenderedScene:
    # One scene as written by `render_gt_views`: GT renders, GT depths, and cameras.
    def __init__(self, path: Path) -> None:
        self.data = torch.load(path)
        self.name = self.data["scene"]
        self.split = self.data["split"]

    def views(self, positions: list[int]) -> dict:
        d = self.data
        n = len(positions)
        return {
            "extrinsics": d["extrinsics"][positions],
            "intrinsics": d["intrinsics"][positions],
            "image": d["images"][positions],
            "depth": d["depths"][positions],
            "near": torch.full((n,), d["near"]),
            "far": torch.full((n,), d["far"]),
            "index": d["index"][positions],
        }

    def example(self, target: str) -> dict:
        return {"context": self.views(self.split["context"]), "target": self.views(self.split[target]), "scene": self.name}

    def observed_gt(self, gt: GTGaussians, tol: float, num_samples: int, seed: int = 0) -> GTGaussians:
        # GT Gaussians seen by the context views, randomly subsampled with a fixed seed.
        ctx = self.views(self.split["context"])
        observed = gt.subset(visible_mask(gt.means, ctx["extrinsics"], ctx["intrinsics"], ctx["depth"], tol))
        n = observed.means.shape[0]
        if n > num_samples:
            idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:num_samples]
            observed = observed.subset(idx)
        return observed


class FixedExample(Dataset):
    # The same example `length` times: one overfit sample per training step.
    def __init__(self, example: dict, length: int) -> None:
        self.example = example
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        return self.example


class OverfitDataModule(LightningDataModule):
    def __init__(self, train_path: Path, val_path: Path, max_steps: int) -> None:
        super().__init__()
        self.train_scene = RenderedScene(train_path)
        self.val_scene = RenderedScene(val_path)
        if self.train_scene.name == self.val_scene.name:
            raise ValueError("validation scene must differ from the training scene")
        self.max_steps = max_steps

    def train_dataloader(self) -> DataLoader:
        return DataLoader(FixedExample(self.train_scene.example("target"), self.max_steps), batch_size=1)

    def val_dataloader(self) -> list[DataLoader]:
        val_scene = self.val_scene.example("target")
        val_scene["target"] = self.val_scene.views(self.val_scene.split["target"] + self.val_scene.split["heldout"])
        examples = (self.train_scene.example("heldout"), val_scene)
        return [DataLoader(FixedExample(e, 1), batch_size=1) for e in examples]
