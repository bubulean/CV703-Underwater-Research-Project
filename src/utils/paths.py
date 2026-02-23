from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass
class DatasetPaths:
    img_root: str
    ann_train: str
    ann_val: str

def project_root() -> str:
    # assumes this file is src/utils/paths.py
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def make_urpc_paths(root: str | None = None) -> DatasetPaths:
    root = root or project_root()
    base = os.path.join(root, "data", "urpc")
    return DatasetPaths(
        img_root=os.path.join(base, "images"),
        ann_train=os.path.join(base, "annotations", "instances_train.json"),
        ann_val=os.path.join(base, "annotations", "instances_val.json"),
    )

def make_duo_paths(root: str | None = None) -> DatasetPaths:
    root = root or project_root()
    base = os.path.join(root, "data", "duo")
    return DatasetPaths(
        img_root=os.path.join(base, "images"),
        ann_train=os.path.join(base, "annotations", "instances_train.json"),
        ann_val=os.path.join(base, "annotations", "instances_val.json"),
    )
