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

# 5. Train Stage 5 models (jepa, gru, scanpathformer) & evaluate horizons (0.25s, 0.50s, 1.00s)
uv run python -m training.train_jepa --version v1 --model jepa --max_epochs 30 --num_workers 0
uv run python -m training.train_jepa --version v1 --model gru --max_epochs 30 --num_workers 0
uv run python -m training.train_jepa --version v1 --model scanpathformer --max_epochs 30 --num_workers 0
uv run python -m training.eval_horizons --version v1 --checkpoint runs/stage5_jepa/v1_jepa/checkpoints/last.ckpt --num_workers 0

# 6. Export full model x dropout x rollout replay bundle & refresh replay_bundles/latest
chmod +x scripts/run_all_train_eval_replay.sh
MAX_INSTANCES=0 EPOCHS=5 ROLLOUT_SEC=30.0 uv run ./scripts/run_all_train_eval_replay.sh v1

# 7. Launch Dashboard (Tab 1: 3D + transcript verification, Tab 2: EDA & folder audit, Tab 3: Reference, Tab 4: Smoke Test & Combinations)
uv run python scripts/build_visitor_site.py --version v1 --out_dir visitor_site --workers 4
uv run streamlit run dashboard/app.py --server.enableCORS=false --server.enableXsrfProtection=false

```

URL

```bash
uv run ngrok http 8501 --traffic-policy-file policy.yml

```

Domain: divergence-convergence.com