```bash
# 1. Ingest v1 (audits folders & skips empty files)
uv run python -m processing.ingest_gaze --version v1

# 2. Project gaze rays onto 3D meshes + cache canonical .npz surfaces
uv run python -m processing.geometry_align --version v1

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