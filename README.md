---
title: BenthicSight
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# BenthicSight

Low-visibility underwater image enhancement (CLAHE) and semantic segmentation powered by FastAPI and `suim_resunet_v8.keras`.

## Project Structure

- `Notebook/` — Training, evaluation, and confusion-matrix / IoU comparison notebooks.
- `Outcomes/` — Exported metrics, plots, and experiment artifacts.
- `Web_Application/` — Backend (`backend/`), frontend (`frontend/`), model weights (`models/`), and `Dockerfile`.

## Run Locally (Windows)

1. **Prerequisites:**
   - Install the latest **Microsoft Visual C++ Redistributable** (`vc_redist`), which TensorFlow/native wheels need on Windows.
   - Install **Python** (note: bleeding-edge Microsoft Store releases can sometimes lag behind TensorFlow wheel support, so keep a Python 3.11/3.12 fallback handy if `pip install` fails).
   - Enable Windows long paths in an **Administrator PowerShell** window so deep package/model paths don't fail:
     ```powershell
     Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
     ```

2. Create and activate a virtual environment, then upgrade `pip`:
   ```powershell
   python -m pip install --upgrade pip

3. Install dependencies:
   pip install -r Web_Application/backend/requirements.txt

4. Start the API and web UI:
   cd Web_Application/backend
   python -m uvicorn app:app --host 127.0.0.1 --port 8000