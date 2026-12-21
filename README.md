---
title: BenthicSight
emoji: 🌊
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
---

# BenthicSight

Low-visibility underwater image enhancement (CLAHE) and semantic segmentation powered by FastAPI and `suim_resunet_v8.keras`.

## Project Structure

- `Notebook/` — Training, evaluation, and confusion-matrix / IoU comparison notebooks.
- `Outcomes/` — Exported metrics, plots, and experiment artifacts.
- `Web_Application/` — Backend (`backend/`), frontend (`frontend/`), model weights (`models/`), and `Dockerfile`.

## Run Locally

1. Create and activate a Python 3.11 virtual environment.
2. Install dependencies:
   ```bash
   pip install -r Web_Application/backend/requirements.txt
3. Start the API and web UI:
   cd Web_Application/backend
   python -m uvicorn app:app --host 127.0.0.1 --port 8000