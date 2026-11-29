Commands

```Bash
# 1. Ingest v1 (audits all 59 folders across the 3 HoloLens directories & skips empty files)
uv run python -m processing.ingest_gaze --version v1

# 2. Project gaze rays onto the 6 Pottery & 2 Dogū 3D meshes + cache canonical .npz surfaces
uv run python -m processing.geometry_align --version v1

# 3. Run Japanese ASR (kotoba-whisper-v2.0-faster) across v1 recordings
uv run python -m processing.transcribe_audio --version v1
uv run python -m processing.transcribe_audio --version v1 --refine --overwrite

# 4. Launch Dashboard (use Tab 2 for EDA & folder audit, Tab 1 for 3D + transcript verification)
uv run streamlit run dashboard/app.py
```
