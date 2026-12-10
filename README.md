```bash
# 1. Ingest v1 (audits folders & skips empty files)
uv run python -m processing.ingest_gaze --version v1

# 2. Project gaze rays onto 3D meshes + cache canonical .npz surfaces
uv run python -m processing.geometry_align --force-cache --num-points 262144

# 3. Run Japanese ASR & optional verification across v1 recordings
uv run python -m processing.transcribe_audio --version v1
uv run python -m processing.transcribe_audio --version v1 --verify --overwrite
uv run python -m processing.gemini_refine_transcripts --version v1 --mode test --model gemini-4-hydrogen
uv run python -m processing.gemini_refine_transcripts --version v1 --mode full --model gemini-4-hydrogen

# 4. Run smoke test & save samples (raw, processed, dataloader, all model/mode/rollout combinations)
chmod +x scripts/run_smoke_test.sh
uv run ./scripts/run_smoke_test.sh v1

# 5. Train Stage 5
uv run python -m training.train_jepa \
  --version v1 \
  --model jepa_text \
  --ptv3_backbone ptv3_sonata \
  --slm_model Qwen/Qwen2.5-1.5B-Instruct \
  --split_by utterance \
  --max_epochs 30 \
  --num_workers 0

# 1. Train jepa_text on remaining objects, holding out default val_vessel_ids ("UD0411(83)" and "SK0035(91)")
uv run python -m training.train_jepa \
  --version v1 \
  --model jepa_text \
  --ptv3_backbone ptv3_sonata \
  --slm_model Qwen/Qwen2.5-1.5B-Instruct \
  --split_by object \
  --max_epochs 30 \
  --num_workers 0

# 2. Or specify custom held-out validation and test object IDs
uv run python -m training.train_jepa \
  --version v1 \
  --model jepa_text \
  --ptv3_backbone ptv3_sonata \
  --slm_model Qwen/Qwen2.5-1.5B-Instruct \
  --split_by object \
  --val_object_ids "UD0411(83)" \
  --test_object_ids "SK0035(91)" \
  --max_epochs 30 \
  --num_workers 0

# 3. Evaluate horizons (0.25s, 0.50s, 1.00s) on the held-out object split
uv run python -m training.eval_horizons \
  --version v1 \
  --split_by object \
  --checkpoint runs/stage5_ptv3_jepa_qwen/v1_jepa_text_ptv3_sonata/checkpoints/last.ckpt \
  --num_workers 0

# 4. Export replay bundle for jepa_text using object-ID split
uv run python scripts/export_replay_bundle.py \
  --version v1 \
  --split_by utterance \
  --models jepa_text \
  --ptv3_backbone ptv3_sonata \
  --slm_model Qwen/Qwen2.5-1.5B-Instruct \
  --epochs 5 \
  --rollout_sec 60.0 \
  --max_instances 0 \
  --num_workers 0
  --embedder_model intfloat/multilingual-e5-large

uv run python scripts/export_replay_bundle.py \
  --version v1 \
  --split_by object \
  --models jepa_text \
  --ptv3_backbone ptv3_sonata \
  --slm_model Qwen/Qwen2.5-1.5B-Instruct \
  --epochs 12 \
  --rollout_sec 60.0 \
  --max_instances 0 \
  --num_workers 0 \
  --embedder_model intfloat/multilingual-e5-large

# 6. Export full model x dropout x rollout replay bundle & refresh replay_bundles/latest
chmod +x scripts/run_all_train_eval_replay.sh
MAX_INSTANCES=0 EPOCHS=5 ROLLOUT_SEC=30.0 uv run ./scripts/run_all_train_eval_replay.sh v1

uv run ./scripts/generate_and_verify.py --checkpoint replay_bundles/20261203_194721/checkpoints/jepa_text__with_dropout_best.pt --num_pottery 8

# 7. Launch Dashboard (Tab 1: 3D + transcript verification, Tab 2: EDA & folder audit, Tab 3: Reference, Tab 4: Smoke Test & Combinations)
uv run python scripts/build_visitor_site.py --version v1 --out_dir visitor_site --workers 4
uv run streamlit run dashboard/app.py --server.enableCORS=false --server.enableXsrfProtection=false

```

URL

```bash
uv run ngrok http 8501 --traffic-policy-file policy.yml

```

Domain: divergence-convergence.com


# misc
uv run python export_transcripts_and_audio.py \
  --version v1 \
  --output_xlsx exports/transcripts_review.xlsx \
  --output_audio_dir exports/audio_by_session


uv run python scripts/validate_dataset_windows.py --version v1 --split_by object --sample_mode spoken --num_samples 8

uv run python scripts/render_diagram_assets.py \
  --checkpoint replay_bundles/20261205_145545/checkpoints/jepa_text__with_dropout_best.pt \
  --version v1 --split_by object --rollout_sec 6.0 --n_flow_steps 16 \
  --out_dir diagram_assets --num_pottery 8

uv run python scripts/generate_and_verify.py \
  --checkpoint replay_bundles/20261205_145545/checkpoints/jepa_text__with_dropout_best.pt \
  --num_pottery 8 --steps 1800 --split_by object

python3 -m http.server 8080 --bind 127.0.0.1

---

# --- data prep (already done, listed for completeness) ---
uv run python -m processing.ingest_gaze --version v1
uv run python -m processing.geometry_align --force-cache --num-points 262144
uv run python -m scripts.rebuild_mesh_cache --mesh-dir data/processed/mesh_features --num-points 262144

# --- gates 0/2 ---
uv run python -m smoke_traj
uv run python -m check_dataset --mode trajectory
uv run python -m check_dataset --mode utterance

# --- Phase A ---
uv run python -m training.train_jepa --phase a --epochs 1 --max_steps 50 \
    --stride_sec 2 --val_max_windows 64 --out runs/a_probe
uv run python -m training.train_jepa --phase a --epochs 1 --out runs/a_ep1
uv run python -m training.train_jepa --phase a --epochs 16 --stop_on_gate --out runs/a

# --- eval ---
uv run python -m training.eval_horizons --checkpoint runs/a/checkpoints/best.pt \
    --no_ptv3 --report_object_split --out_json runs/a/eval.json

# --- Phase B chained from A ---
uv run python -m training.train_jepa --phase b --slm \
    --init_from runs/a/checkpoints/best.pt --out runs/b

# --- Phase C curriculum, gate each stage ---
uv run python -m training.train_jepa --phase c --stage 1 --slm \
    --init_from runs/b/checkpoints/best.pt --out runs/c1

# --- export ---
uv run python -m scripts.export_replay_bundle \
    --checkpoints runs/a/checkpoints/best.pt --no_train

---


```bash
# prereq: v2 mesh caches
uv run python processing/rebuild_mesh_cache.py --num-points 262144
```

```bash
# smoke test with diversity (~15 min)
mkdir -p logs
uv run python -u -m scripts.export_replay_bundle \
  --pipeline abc --c_stages 1 --dropout_modes with_dropout \
  --max_steps 20 --epochs_a 1 --epochs_b 1 --epochs_c 1 \
  --horizons 2,3,5 --yaw_prob 0.5 --feedback_noise 0.02 \
  --train_stride_sec 1 --eval_stride_sec 4 \
  --num_eval_items 2 --gen_items 2 --val_max_windows 32 \
  --bf16 --gate_policy continue --fresh --num_workers 4 \
  --out_dir replay_bundles/smoke_div 2>&1 | tee logs/smoke_div.log
```

```bash
# phase A full (diversity on)
uv run python -u -m scripts.export_replay_bundle \
  --pipeline a --epochs_a 16 \
  --horizons 2,3,5,8 --yaw_prob 0.5 --feedback_noise 0.02 \
  --train_stride_sec 1 --bf16 --num_workers 4 --report_object_split \
  --out_dir replay_bundles/phase_a_div 2>&1 | tee logs/phase_a_div.log
```

```bash
# full curriculum, foreground
uv run python -u -m scripts.export_replay_bundle \
  --pipeline abc --c_stages 1 2 3 4 5 6 \
  --dropout_modes with_dropout --epochs_a 16 --epochs_b 10 \
  --horizons 2,3,5,8,10,15,30 --yaw_prob 0.5 --feedback_noise 0.02 \
  --train_stride_sec 1 --bf16 --dedupe_mesh --num_workers 4 \
  --export_phases all --report_object_split --resume_pipeline \
  --out_dir replay_bundles/full_div 2>&1 | tee logs/full_div.log
```

```bash
# full curriculum, background with full logging
mkdir -p logs
RUN=full_div_$(date +%Y%m%d_%H%M%S)
nohup env PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
  uv run python -u -m scripts.export_replay_bundle \
    --pipeline abc --c_stages 1 2 3 4 5 6 \
    --dropout_modes with_dropout --epochs_a 16 --epochs_b 10 \
    --horizons 2,3,5,8 --context_range 1.0,3.0 --val_context_sec 2.0 --yaw_prob 0.5 --feedback_noise 0.02 \
    --train_stride_sec 1 --bf16 --dedupe_mesh --num_workers 4 \
    --export_phases all --report_object_split --resume_pipeline \
    --gate_policy continue \
    --out_dir replay_bundles/$RUN > logs/$RUN.log 2>&1 &
echo $! > logs/$RUN.pid
echo "run=$RUN log=logs/$RUN.log"
```

mkdir -p logs
RUN=full_div_20261209_140054
nohup env PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
  uv run python -u -m scripts.export_replay_bundle \
    --pipeline abc --c_stages 1 2 3 4 5 6 \
    --dropout_modes with_dropout --epochs_a 16 --epochs_b 10 \
    --horizons 2,3,5,8 --context_range 1.0,3.0 --val_context_sec 2.0 --yaw_prob 0.5 --feedback_noise 0.02 \
    --train_stride_sec 1 --bf16 --dedupe_mesh --num_workers 4 \
    --export_phases all --report_object_split --resume_pipeline \
    --gate_policy continue \
    --out_dir replay_bundles/$RUN > logs/$RUN.log 2>&1 &
echo $! > logs/$RUN.pid
echo "run=$RUN log=logs/$RUN.log"

```bash
# monitor
tail -f logs/$RUN.log
watch -n 60 'tail -n 3 logs/$RUN.log; for g in replay_bundles/$RUN/runs/*/gates.json; do echo "== $g"; cat $g; done'
```

```bash
# standalone eval on test split (no diversity flags — eval is deterministic)
uv run python -m training.eval_horizons \
  --checkpoint replay_bundles/full_div/runs/phasec6__with_dropout/checkpoints/best.pt \
  --split_by object --generation_items 8 --rollout_sec 30 \
  --report_object_split --out_json eval_reports/phasec6.json
```

```bash
# export only, no training
uv run python -u -m scripts.export_replay_bundle --no_train \
  --checkpoints replay_bundles/full_div/runs/phasea__with_dropout/checkpoints/best.pt \
              replay_bundles/full_div/runs/phaseb__with_dropout/checkpoints/best.pt \
              replay_bundles/full_div/runs/phasec6__with_dropout/checkpoints/best.pt \
  --export_phases all --dedupe_mesh \
  --num_eval_items 8 --gen_items 8 --rollout_sec 30 --num_workers 4 \
  --out_dir replay_bundles/export_only 2>&1 | tee logs/export_only.log
```

# 1. generate + verify (writes the bundle and per-object verification.json)
uv run python scripts/generate_and_verify.py \
  --checkpoint replay_bundles/full_div_20261209_140054/runs/phase_c6__with_dropout/checkpoints/best.pt \
  --text_trigger onset --onset_threshold 0.30 \
  --top_k_texts 0 --max_chars 96 --show_raw \
  --out_dir replay_bundles/verify_top


uv run python scripts/generate_and_verify.py \
  --checkpoint replay_bundles/full_div_20261209_140054/runs/phase_c6__with_dropout/checkpoints/best.pt \
  --steps 1800 --context_sec 2.0 \
  --text_trigger onset --onset_threshold 0.30 --top_k_texts 10 \
  --eval_horizon_sec 5.0 --eval_stride_sec 2.0 \
  --eval_max_windows_per_session 16 --eval_batch 4 \
  --eval_rollout_sec 30 --eval_rollout_sessions 2 \
  --out_dir replay_bundles/verify_test

# 1. bundle (your command, unchanged)
uv run python scripts/generate_and_verify.py \
  --checkpoint replay_bundles/full_div_20261209_140054/runs/phase_c6__with_dropout/checkpoints/best.pt \
  --steps 1800 --context_sec 2.0 \
  --text_trigger onset --onset_threshold 0.30 --top_k_texts 10 \
  --eval_horizon_sec 5.0 --eval_stride_sec 2.0 \
  --eval_max_windows_per_session 16 --eval_batch 4 \
  --eval_rollout_sec 30 --eval_rollout_sessions 2 \
  --out_dir replay_bundles/verify_test

# 2. paper-ready diagrams (input | model | output | stage cards)
uv run python scripts/render_diagram_assets.py \
  --bundle replay_bundles/verify_test --out_dir diagram_assets

# 3. site (copies diagrams + embeds stage/config data for results.html)
uv run python scripts/build_results_site.py \
  --bundle replay_bundles/verify_test --out_dir results_site \
  --diagram_dir diagram_assets

# 4. serve
python3 -m http.server 8080
