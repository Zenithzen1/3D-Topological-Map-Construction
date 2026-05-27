from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Tuple
import json
import yaml


@dataclass
class PairSelectionConfig:
    alpha: float = 5.0
    beta: float = 45.0
    gamma: float = 40.0
    reference_height: float = 0.0
    delta_height: float = 50.0
    num_sample_points: int = 25


@dataclass
class BundleAdjustmentConfig:
    enabled: bool = True
    sift_nfeatures: int = 10000
    sift_contrastThreshold: float = 0.04
    sift_edgeThreshold: int = 10
    match_ratio: float = 0.75
    ransac_threshold: float = 3.0
    vcp_grid_lat: int = 20
    vcp_grid_lon: int = 20
    vcp_grid_height: int = 10


@dataclass
class RadiometricConfig:
    enabled: bool = True
    tau: float = 2.0
    output_min: int = 0
    output_max: int = 255


@dataclass
class PatchCroppingConfig:
    target_patch_size: Optional[Tuple[int, int]] = None
    block_size_x: float = 500.0
    block_size_y: float = 500.0
    block_overlap: float = 0.1
    padding: int = 16
    projection_heights: Optional[List[float]] = None


@dataclass
class FeatureExtractionConfig:
    in_channels: int = 1
    # paper uses 8 so pyramid ends up {64, 32, 8}
    base_channels: int = 8


@dataclass
class CostVolumeConfig:
    num_stages: int = 3
    # WHU-TLC: 64/32/8
    num_depth_planes: List[int] = field(default_factory=lambda: [64, 32, 8])
    # stage 1 derived from full range
    depth_intervals: List[Optional[float]] = field(
        default_factory=lambda: [None, 5.0, 2.5]
    )
    height_min: Optional[float] = None
    height_max: Optional[float] = None


@dataclass
class RegularizationConfig:
    enc_channels: List[int] = field(default_factory=lambda: [16, 32])
    proj_channels: int = 8
    gru_kernel_size: int = 3


@dataclass
class LossConfig:
    # paper: {0.5, 1, 2}
    stage_weights: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    smooth_l1_beta: float = 1.0


@dataclass
class PostProcessingConfig:
    reprojection_threshold: float = 1.0
    min_consistent_views: int = 1
    # 5 m for WHU-TLC. 0.3 m for MVS3D
    dsm_resolution: float = 5.0
    mad_factor: float = 3.0
    min_observations_for_mad: int = 3


@dataclass
class SelfRefinementConfig:
    psi: float = 1.0
    z: int = 1
    min_valid_ratio: float = 0.1
    num_epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    stage_weights: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])


@dataclass
class PreprocessConfig:
    image_dir: str = "./data/images"
    rpc_dir: str = "./data/rpc"
    output_dir: str = "./data/preprocessed"
    dem_path: Optional[str] = None
    rpc_format: str = "geotiff"
    num_views: int = 3
    pair_selection: PairSelectionConfig = field(default_factory=PairSelectionConfig)
    bundle_adjustment: BundleAdjustmentConfig = field(default_factory=BundleAdjustmentConfig)
    radiometric: RadiometricConfig = field(default_factory=RadiometricConfig)
    patch_cropping: PatchCroppingConfig = field(default_factory=PatchCroppingConfig)

    def to_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str) -> "PreprocessConfig":
        with open(path, "r") as f:
            d = yaml.safe_load(f)
        return cls._from_dict(d)

    @classmethod
    def from_json(cls, path: str) -> "PreprocessConfig":
        with open(path, "r") as f:
            d = json.load(f)
        return cls._from_dict(d)

    @classmethod
    def _from_dict(cls, d: dict) -> "PreprocessConfig":
        sub_map = {
            "pair_selection": PairSelectionConfig,
            "bundle_adjustment": BundleAdjustmentConfig,
            "radiometric": RadiometricConfig,
            "patch_cropping": PatchCroppingConfig,
        }
        for key, sub_cls in sub_map.items():
            if key in d and isinstance(d[key], dict):
                d[key] = sub_cls(**d[key])
        return cls(**d)


@dataclass
class SatMVSNetConfig:
    feature_extraction: FeatureExtractionConfig = field(default_factory=FeatureExtractionConfig)
    cost_volume: CostVolumeConfig = field(default_factory=CostVolumeConfig)
    regularization: RegularizationConfig = field(default_factory=RegularizationConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    num_views: int = 3

    def to_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str) -> "SatMVSNetConfig":
        with open(path, "r") as f:
            d = yaml.safe_load(f)
        sub_map = {
            "feature_extraction": FeatureExtractionConfig,
            "cost_volume": CostVolumeConfig,
            "regularization": RegularizationConfig,
            "loss": LossConfig,
        }
        for key, sub_cls in sub_map.items():
            if key in d and isinstance(d[key], dict):
                d[key] = sub_cls(**d[key])
        return cls(**d)
