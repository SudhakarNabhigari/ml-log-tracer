# LOG TRACER — Machine Learning-Based Intelligent Log Analysis System

LOG TRACER is an end-to-end Machine Learning application that analyzes server log PDF files and classifies extracted log records as **NORMAL** or **ANOMALY**.

## Architecture & Tech Stack

- **ML Pipeline (`ml/`)**: Scikit-learn, Pandas, NumPy, Joblib
  - `ml/prepare_data.py`: Inspects and extracts a deterministic uniform sample (`23,740` records) from the public **LogHub BGL (Blue Gene/L)** dataset.
  - `ml/features.py`: Shared leak-free `LogFeatureTransformer` combining sublinear TF-IDF unigrams/bigrams with 25 structured log features (severity encoding, message length, digit ratio, keyword flags, IP/hex indicators, timestamp hour/off-hours flags, component flags, and training-corpus pattern frequency).
  - `ml/train.py`: Executes data cleaning, EDA summary, 80/20 stratified split, 5-fold cross-validation across 5 model families (Logistic Regression baseline, Decision Tree, Random Forest, Gradient Boosting, Calibrated Linear SVM), GridSearchCV hyperparameter tuning, Soft Voting Ensemble, Model Diversity disagreement analysis, Explainability, Error Analysis, and Joblib persistence (`models/log_tracer_pipeline.joblib` + `models/model_artifacts.json`).
- **Backend API (`backend/`)**: Python FastAPI + Uvicorn + SQLite + ReportLab + PyPDF + Tesseract OCR
  - Endpoints: `/api/health`, `/api/model-info`, `/api/model-performance`, `/api/extract-pdf`, `/api/predict`, `/api/analyze-pdf`, `/api/history`, `/api/history/{id}`, `/api/reports/{id}/pdf`, `/api/reports/{id}/csv`, `/api/sample-pdf`.
- **Frontend & Orchestration (`src/`, `server.ts`)**: React, TypeScript, Tailwind CSS (White & Orange theme), Express proxy on port `3000` spawning FastAPI on port `8765`.

## Dataset Selection Note

LogHub `HDFS_2k` was inspected first (`LineId, Date, Time, Pid, Level, Component, Content, EventId, EventTemplate`) and found to lack per-record ground-truth labels (while `HDFS_v1` labels apply to `BlockId` traces rather than individual lines). Therefore, **LogHub BGL** (`https://zenodo.org/records/8196385/files/BGL.zip`) was used as the verified LogHub alternative with explicit per-record `NORMAL` (`-`) and `ANOMALY` alert labels.

## Setup & Execution Commands

1. **Install Python and OCR dependencies**:
   ```bash
   sudo apt-get install -y tesseract-ocr poppler-utils
   pip install -r requirements.txt
   ```
2. **Install Node.js dependencies**:
   ```bash
   npm install
   ```
3. **Prepare dataset and train/persist ML models** (already pre-trained in `models/`):
   ```bash
   python3 ml/prepare_data.py
   python3 ml/train.py
   ```
4. **Run the full-stack application (Port 3000)**:
   ```bash
   npm run dev
   ```
   Or build and start in production mode:
   ```bash
   npm run build
   NODE_ENV=production npm start
   ```
