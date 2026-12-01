from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class KinematicsConfig:
# Dataset versions on /mnt/d/storage/jomon_kaen/d3dj
    dataset_version: str = "v1"  # "raw", "v1", or "v2"
    dataset_roots: Dict[str, Path] = field(
        default_factory=lambda: {
            "raw": Path("/mnt/d/storage/jomon_kaen/d3dj/raw_dynamic_3D_jomon"),
            "v1": Path("/mnt/d/storage/jomon_kaen/d3dj/v1_dynamic_3D_jomon"),
            "v2": Path("/mnt/d/storage/jomon_kaen/d3dj/v2_dynamic_3D_jomon"),
        }
    )
    # Shared 3D mesh directory (update if meshes reside inside each session folder)
    raw_mesh_dir: Path = Path("/mnt/d/storage/jomon_kaen/d3dj/models")

    # Processed outputs (isolated by dataset_version)
    processed_root: Path = Path("data/processed")

    @property
    def active_raw_dir(self) -> Path:
        return self.dataset_roots[self.dataset_version]

    @property
    def processed_traj_dir(self) -> Path:
        return self.processed_root / self.dataset_version / "trajectories"

    @property
    def processed_transcript_dir(self) -> Path:
        return self.processed_root / self.dataset_version / "transcripts"

    @property
    def mesh_feature_dir(self) -> Path:
        return self.processed_root / "mesh_features"

    @property
    def manifest_path(self) -> Path:
        return self.processed_root / self.dataset_version / "session_manifest.parquet"

    @property
    def folder_audit_path(self) -> Path:
        return self.processed_root / self.dataset_version / "folder_audit.parquet"

    # Expected 8 artifacts per complete session
    pottery_ids: List[str] = field(
        default_factory=lambda: [
            "IN0009(5)",
            "NM0154(42)",
            "SK0003(58)",
            "TJ0005(64)",
            "UD0302(78)",
            "UD0411(83)",
        ]
    )
    dogu_ids: List[str] = field(
        default_factory=lambda: [
            "NZ0001(90)",
            "SK0035(91)",
        ]
    )
    expected_artifacts_per_session: int = 8

    # Default validation split (1 pottery + 1 dogu held out for zero-leakage eval)
    val_vessel_ids: List[str] = field(
        default_factory=lambda: [
            "UD0411(83)",
            "SK0035(91)",
        ]
    )

    # Spatial & Kinematic Parameters
    hololens_2_spatial_error_mm: float = 1.5
    ray_miss_threshold_mm: float = 5.0
    savgol_window: int = 5
    savgol_polyorder: int = 2
    fixation_ang_vel_thresh_deg_s: float = 30.0
    dropout_gap_sec: float = 0.10
    target_hz: float = 30.0

    # Mesh Cache & Display
    mesh_cache_num_points: int = 32768
    max_mesh_faces_display: int = 25000

    # Japanese-only Local ASR (faster-whisper)
    asr_model_id: str = "kotoba-tech/kotoba-whisper-v2.0-faster"
    asr_language: str = "ja"
    asr_device: str = "cuda"
    asr_compute_type: str = "float16"