from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class KinematicsConfig:
    """Dataset versions live on /mnt/d/storage/jomon_kaen/d3dj"""

    dataset_version: str = "v1"
    dataset_roots: Dict[str, Path] = field(default_factory=lambda: {
        "raw": Path("/mnt/d/storage/jomon_kaen/d3dj/raw_dynamic_3D_jomon"),
        "v1": Path("/mnt/d/storage/jomon_kaen/d3dj/v1_dynamic_3D_jomon"),
        "v2": Path("/mnt/d/storage/jomon_kaen/d3dj/v2_dynamic_3D_jomon"),
    })
    raw_mesh_dir: Path = Path("/mnt/d/storage/jomon_kaen/d3dj/models")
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

    pottery_ids: List[str] = field(default_factory=lambda: [
        "IN0009(5)", "NM0154(42)", "SK0003(58)", "TJ0005(64)", "UD0302(78)", "UD0411(83)"])
    dogu_ids: List[str] = field(default_factory=lambda: ["NZ0001(90)", "SK0035(91)"])
    expected_artifacts_per_session: int = 8
    val_vessel_ids: List[str] = field(default_factory=lambda: ["UD0411(83)", "SK0035(91)",])

    hololens_2_spatial_error_mm: float = 1.5
    ray_miss_threshold_mm: float = 5.0
    savgol_window: int = 5
    savgol_polyorder: int = 2
    fixation_ang_vel_thresh_deg_s: float = 30.0
    dropout_gap_sec: float = 0.10
    target_hz: float = 30.0

    mesh_cache_num_points: int = 32768
    max_mesh_faces_display: int = 25000

    asr_model_id: str = "kotoba-tech/kotoba-whisper-v2.0-faster"
    asr_language: str = "ja"
    asr_device: str = "cuda"
    asr_compute_type: str = "float16"