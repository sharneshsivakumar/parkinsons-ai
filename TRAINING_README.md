# Parkinson's AI - Model Training Guide

## Quick Start

### 1. Install Dependencies
```powershell
.\venv39\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Training Data
```powershell
python generate_training_data.py
```

This creates synthetic datasets:
- **Spirals**: 200 training + 50 validation images (Healthy/Parkinson's)
- **Brain Scans**: 400 training + 100 validation images (4 severity levels)

### 3. Train Models
```powershell
python train_models.py
```

Training takes ~10-20 minutes depending on your hardware.

### 4. Integrate Models
Update `routes/tool.py` to use trained models instead of mock predictions.

---

## Model Architectures

### Spiral Model
- **Input**: 224x224 RGB images
- **Architecture**: 4-layer CNN
- **Output**: 2 classes (Healthy, Parkinson's)
- **File**: `models/spiral_model.h5`

### Brain Scan Model
- **Input**: 224x224 RGB images  
- **Architecture**: 4-layer CNN with BatchNorm
- **Output**: 4 classes (Healthy, Early, Moderate, Advanced)
- **File**: `models/brain_model.h5`

---

## Using Real Datasets

For production use, replace synthetic data with real datasets:

1. **Spiral Drawings**: Search Kaggle for "Parkinson's spiral drawing dataset"
2. **Brain Scans**: Download PPMI or NTUA datasets (see `brain_datasets_research.md`)

Place real data in:
```
training_data/
├── spirals/
│   ├── train/
│   │   ├── healthy/
│   │   └── parkinsons/
│   └── val/
└── brain_scans/
    ├── train/
    │   ├── healthy/
    │   ├── early/
    │   ├── moderate/
    │   └── advanced/
    └── val/
```

Then run `python train_models.py` again.
