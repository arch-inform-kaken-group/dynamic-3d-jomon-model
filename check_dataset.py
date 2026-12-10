"""Step-2 gate: cloud density, bias health, window counts, one real batch through the model."""
import argparse, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import KinematicsConfig
from models.sequence_dataset import (JomonGazeSequenceDataset, UtteranceEmbedder,
                                     build_dataset_splits, collate_gaze_windows)
from models.trajectory_jepa import SurfaceGroundedTrajectoryJEPA
from models.trajectory_jepa_text import compute_jepa_text_losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="trajectory", choices=["trajectory", "utterance"])
    ap.add_argument("--probe", type=int, default=24)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = KinematicsConfig()
    splits = build_dataset_splits(cfg, split_by="utterance")
    emb = UtteranceEmbedder()
    ds = JomonGazeSequenceDataset(splits["train"], emb, mode=a.mode, is_train=False)

    uniq, radii, alive = [], [], []
    t0 = time.perf_counter()
    for i in range(min(a.probe, len(ds))):
        s = ds[i]
        uniq.append(float(s["foveal_unique_frac"]))
        radii.append(float(s["foveal_radius_mm"]))
        alive.append(float((s["log_gaze_bias"] > -13.0).float().mean()))
    print(f"[cloud] unique_frac mean={np.mean(uniq):.3f} min={np.min(uniq):.3f}")
    print(f"[cloud] radius mm  mean={np.mean(radii):.1f} max={np.max(radii):.1f}")
    print(f"[bias ] frac > -13 mean={np.mean(alive):.4f}  (must be > 0.001)")
    print(f"[data ] {a.probe} items in {time.perf_counter()-t0:.1f}s")
    assert np.min(uniq) > 0.90, "foveal cloud is duplicating points — rerun cache rebuild"
    assert np.mean(alive) > 1e-3, "gaze bias is degenerate — raise spatial_sigma_mm"

    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0,
                    collate_fn=collate_gaze_windows)
    batch = next(iter(dl))
    batch = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    C = batch["ctx_x"].size(-1)
    m = SurfaceGroundedTrajectoryJEPA(C, use_ptv3=False).to(a.device).train()
    out = m(batch)
    z = torch.zeros((), device=a.device)
    out.update(text_loss=z, text_flow_loss=z.clone(), phase="a")
    loss, met = compute_jepa_text_losses(out, batch, text_weight=0.0)
    loss.backward()
    print(f"[model] fut_len={batch['fut_pos_norm'].size(1)} chunks={int(out['n_chunks'])} "
          f"loss={float(loss.detach()):.3f}")
    for k in ("miss_rate", "head_speed_p95_mm", "head_drift_mm", "gaze_path_mm",
              "tanh_saturation_frac", "sample_teacher_gap_mm", "onset_pos_frac"):
        if k in met:
            print(f"  {k:>24s} : {float(met[k]):.3f}")
    if a.mode == "utterance":
        print("[utt] texts:", batch["utterance_text"])
        print("[utt] pre/post:", tuple(batch["pre_x"].shape), tuple(batch["post_x"].shape))
    print("STEP-2 GATE PASS")


if __name__ == "__main__":
    main()