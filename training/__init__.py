"""Training package for JEPA v2.

Lazy re-exports only (PEP 562). Eager imports here caused circular imports and
broke `python -m training.train_jepa`, so nothing is imported at package load.
"""
from typing import Any

_EVAL = (
    "HORIZONS", "compute_horizon_metrics", "compute_head_metrics",
    "compute_onset_metrics", "compute_text_metrics", "chunk_drift",
    "evaluate_trajectory", "evaluate_utterance", "evaluate_generation",
    "build_model", "load_model_from_checkpoint", "make_dataset",
    "phase_a_gates", "phase_b_gates",
)
_TRAIN = (
    "A_WEIGHTS", "B_WEIGHTS", "C_STAGES", "build_arg_parser", "run_training",
    "save_checkpoint", "build_param_groups", "micro_batch_for", "group_of", "git_sha",
)
# Old Lightning-era names -> what to use instead. Raised, never silently shimmed.
_RENAMED = {
    "evaluate_model_on_records": "training.eval_horizons.evaluate_trajectory",
    "load_checkpoint_strict": "training.eval_horizons.load_model_from_checkpoint",
    "load_speech_embedder": "models.sequence_dataset.load_embedder_for_checkpoint",
    "GazeTrajectoryLightningModule": "training.train_jepa.run_training (Lightning removed)",
    "build_model_from_name": "training.eval_horizons.build_model",
    "compute_model_losses": "models.trajectory_jepa_text.compute_jepa_text_losses",
    "solve_flow_probe": "models.trajectory_jepa.solve_flow",
}

__all__ = [*_EVAL, *_TRAIN]


def __getattr__(name: str) -> Any:
    if name in _RENAMED:
        raise AttributeError(
            f"'{name}' was removed in the v2 architecture. Use {_RENAMED[name]} instead."
        )
    if name in _EVAL:
        from training import eval_horizons as _m
        return getattr(_m, name)
    if name in _TRAIN:
        from training import train_jepa as _m
        return getattr(_m, name)
    raise AttributeError(f"module 'training' has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(globals()))