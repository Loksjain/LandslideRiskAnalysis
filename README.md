# Landslide Prediction Toolkit

A FastAPI/Flask backend with a React + Leaflet frontend for landslide risk mapping. It ensembles U-Net and DeepLabV3+ segmentation outputs to estimate risk levels from satellite imagery.

## What's inside
- app/: inference utilities and APIs (FastAPI in main.py, Flask in landslide_prediction_api.py, data loading in model_utils.py).
- frontend/: Vite + React UI to pick points or search places and visualize the returned risk map.
- train_models.py: training pipeline for U-Net and DeepLabV3+ on Landslide4Sense-style HDF5 data.
- requirements.txt: Python dependencies for inference and training.

## Prerequisites
- Python 3.10+ and pip
- Node.js 18+ and npm
- Internet access for geocoding (Nominatim) and satellite tiles (Yandex static maps)
- GPU recommended for training TensorFlow models

## Backend (FastAPI, recommended)
1) python -m venv .venv
2) .\.venv\Scripts\Activate.ps1  # or source .venv/bin/activate on macOS/Linux
3) pip install -r requirements.txt
4) Place pretrained weights at the repository root (kept out of git):
   - landslide_unet_model.h5
   - landslide_deeplab_model.h5
   - landslide_ensemble.pkl
5) Run the API: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

The /predict endpoint fetches a static map, runs inference, and returns a base64 risk map plus summary stats.

### Flask alternative
python app/landslide_prediction_api.py  # listens on port 5000 with the same weights

## API quick reference (FastAPI)
- POST /predict  
  Body (JSON): either { "lat": 27.7, "lon": 85.3, "zoom": 16 } or { "location_name": "Kathmandu", "zoom": 16 }  
  Response fields: landslide_present ("yes"/"no"), risk_level ("High"/"Low"), optional risk_map_image (base64 PNG)

Example:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"location_name":"Kathmandu","zoom":16}'
```

## Frontend (React + Vite)
1) cd frontend
2) npm install
3) If your backend is not at http://localhost:8000, update the API URL in frontend/src/api.js and the fetch call in frontend/src/App.jsx.
4) npm run dev -- --host --port 5173

The map lets you click to set coordinates or search by name, then renders the returned risk map.

## Training the models
- train_models.py expects a Landslide4Sense-style dataset with TrainData/img/*.h5 and TrainData/mask/*.h5 paths (adjust prepare_dataset() to point to your data root).
- Run python train_models.py to train U-Net and DeepLabV3+ and save weights under models/.
- The runtime API looks for the exported weights at the repository root; copy or symlink what you need after training.

## Model artifacts & storage
Model and dataset files (*.h5, *.pkl, etc.) are ignored via .gitignore. Keep them in external storage or releases rather than committing them to the repository.
