# Speech Emotion Recognition (SER)

Deep learning & speech signal processing pipeline to recognize human emotions (**neutral, calm, happy, sad, angry, fearful, disgust, surprised**) from speech audio using **MFCC + Δ + ΔΔ** features and **CNN / BiLSTM / CRNN** architectures trained on **RAVDESS** (with built-in loader support for **EMO-DB** and **TESS**).

## Project Structure

```text
speech_emotion_recognition/
├── data/
│   ├── ravdess/                # Extracted RAVDESS Actor_01..Actor_24 WAV files
│   └── cache/                  # Cached MFCC & summary features
├── models/
│   ├── best_model.pt           # Best single PyTorch checkpoint + scaler metadata
│   ├── cnn_best.pt             # 2D SE-CNN checkpoint
│   ├── bilstm_best.pt          # BiLSTM + Attention checkpoint
│   ├── crnn_best.pt            # Hybrid CRNN (CNN + BiLSTM + Attn) checkpoint
│   └── sklearn_baselines.joblib
├── outputs/
│   ├── eda_overview.png
│   ├── training_curves.png
│   ├── model_comparison.png
│   ├── confusion_matrices.png
│   ├── per_emotion_metrics.png
│   └── metrics_summary.json
├── src/
│   ├── config.py               # Paths, audio/feature settings, speaker splits
│   ├── dataset.py              # RAVDESS / EMO-DB / TESS loaders
│   ├── features.py             # Silence trimming, peak norm, MFCC+Δ+ΔΔ, summary features
│   ├── models.py               # SpeechCNN, SpeechBiLSTM, SpeechCRNN
│   ├── eda.py                  # EDA visualizations & audio audit
│   ├── train.py                # End-to-end training, evaluation & bootstrap CIs
│   └── predict.py              # CLI inference tool
├── app.py                      # Interactive web UI (upload audio or record mic)
├── start_app.bat               # One-click Windows launcher
└── requirements.txt
```

## Methodology & Leak-Free Design

- **Speaker-Independent Split**: RAVDESS's 24 actors are split strictly by speaker (balanced male/female) so the model is evaluated on **completely unseen voices**:
  - Train: Actors 01–18 (1,080 original clips + training-only waveform augmentations)
  - Val: Actors 19–20 (120 clips, untouched)
  - Test: Actors 21–24 (240 clips, untouched)
- **Strict Featurization Ordering**: All scalers (per-channel MFCC mean/std and `StandardScaler`) are fitted **only on the training set**.
- **Signal Processing**: Mono 22.05 kHz → silence trim (`top_db=25`) → peak normalization → center pad/crop to 3.5 s → **40 MFCCs + Δ MFCCs + ΔΔ MFCCs** (`[3, 40, 151]`).
- **Training-Only Augmentation**: Additive noise, pitch shift (±1.5/2 semitones), time stretch (0.88–1.12×), time shift + gain jitter, and on-the-fly **SpecAugment** (time/frequency masking).
- **Class Imbalance Handling**: Inverse-frequency class weights in `CrossEntropyLoss` (since `neutral` has half as many clips as other emotions in RAVDESS) with label smoothing (`0.08`).
- **Metrics**: Accuracy, Macro-F1, Weighted-F1, Unweighted Average Recall (UAR), 95% bootstrap confidence intervals, confusion matrices, and gender/intensity slice analysis.

## Usage

### 1. Train & Evaluate All Models
```powershell
.venv\Scripts\python.exe -m src.train --dataset ravdess --epochs 70
```

### 2. Predict on Any Audio File (CLI)
```powershell
.venv\Scripts\python.exe -m src.predict path\to\speech.wav
```

### 3. Launch Interactive Web Demo
Double-click `start_app.bat` or run:
```powershell
.venv\Scripts\python.exe app.py
```
Then open `http://127.0.0.1:7860` to upload a `.wav`/`.flac`/`.ogg` file or record directly from your microphone.
