"""Typed configuration for CRF-QA, loaded from ``configs/*.toml``."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "cryoet_vesicles.toml"


@dataclass
class DataConfig:
    dataset: str = "cryoet"                  # cryoet | placenta | fibsem
    root: str = "data/CryoET_Synaptic_Vesicle"
    voxel_size_angstrom: float = 15.84
    record_id: str = "24830753"              # Zenodo record
    remote_zip: str = ""                     # zip to fetch members from ("" = data must be local)
    remote_members: str = ""                 # regex of zip members to fetch
    zip_subdir: str = ""                     # sub-folder of root receiving the members
    remote_files: tuple[str, ...] = ()       # plain files of the record (e.g. CSVs)
    classes: tuple[int, ...] = ()            # foreground label values; () = infer from candidates


@dataclass
class PreprocessConfig:
    clip_percentiles: tuple[float, float] = (1.0, 99.0)
    smoothing_sigma_zyx: tuple[float, float, float] = (0.5, 1.0, 1.0)
    slab_depth: int = 0                      # >0: process volumes in z-slabs of this depth (memory)


@dataclass
class EnergyConfig:
    axis_weights_zyx: tuple[float, float, float] = (0.5, 1.0, 1.0)
    edge_sigma_scale: float = 1.0
    term_weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
    core_agreement: float = 0.8
    gmm_components: int = 2
    fragment_max_voxels: int = 20
    merged_min_voxels: int = 16000
    sphericity_min_voxels: int = 200
    sphericity_floor: float = 0.55
    physics: str = "vesicles"                # vesicles | tissue | lamella
    small_component_voxels: int = 64         # tissue/lamella: islands and holes below this size
    layout_above: tuple = ()                 # lamella: ((upper_class, lower_class), ...)
    boundary_moves: str = "in_plane"         # phi_edge moves: in_plane (missing wedge) | 3d


@dataclass
class SpatialConfig:
    mean_field_updates: int = 5
    mean_field_sigma_zyx: tuple[float, float, float] = (0.5, 1.5, 1.5)
    mean_field_strength: float = 2.0
    edge_weight: float = 0.5
    export_downsample: int = 1               # block-mean factor for exported heatmaps / ROI search
    validation_stride: int = 1               # voxel subsampling for localisation metrics (big volumes)


@dataclass
class TriageConfig:
    risk_lambda: float = 1.0
    roi_window_zyx: tuple[int, int, int] = (64, 64, 64)
    roi_count: int = 3
    roi_downsample: int = 4


@dataclass
class CRFQAConfig:
    data: DataConfig = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    triage: TriageConfig = field(default_factory=TriageConfig)

    @classmethod
    def from_toml(cls, path: str | Path | None = None) -> "CRFQAConfig":
        path = Path(path) if path is not None else DEFAULT_CONFIG
        if not path.is_file():
            return cls()
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
        config = cls()
        for section in fields(config):
            values = raw.get(section.name, {})
            target = getattr(config, section.name)
            known = {item.name: item for item in fields(target)}
            for key, value in values.items():
                if key not in known:
                    raise KeyError(f"Unknown config key [{section.name}].{key} in {path}")
                setattr(target, key, tuple(value) if isinstance(value, list) else value)
        return config

    def to_dict(self) -> dict:
        def convert(value):
            if is_dataclass(value):
                return {item.name: convert(getattr(value, item.name)) for item in fields(value)}
            if isinstance(value, tuple):
                return list(value)
            return value
        return convert(self)
