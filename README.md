# 🎭 DeepShield — AI-Powered Deepfake Detection System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9--3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Django](https://img.shields.io/badge/Django-4.x-092E20?style=for-the-badge&logo=django&logoColor=white)
![TIMM](https://img.shields.io/badge/TIMM-NesT--Small-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-4285F4?style=for-the-badge&logo=google&logoColor=white)

**A production-ready deepfake detection web application that fuses visual forensics with physiological rPPG signals for state-of-the-art, cross-dataset generalization.**

[🚀 Quick Start](#-quick-start) · [🧠 Architecture](#-model-architecture) · [📊 Performance](#-model-performance) · [🌐 Web App](#-web-application) · [📁 Project Structure](#-project-structure)

</div>

---

## 📌 Overview

DeepShield is an end-to-end deepfake video detection system built as a final-year research project. It goes beyond simple frame-level classification by combining two complementary detection signals:

1. **Visual Forensics** — A temporally-aware vision transformer ([NesT-Small](https://arxiv.org/abs/2105.12723)) backbone with a Transformer encoder that analyses facial artifact patterns across video clips.
2. **rPPG Signal Analysis** — Remote Photoplethysmography (rPPG) features extracted from forehead, left-cheek, and right-cheek ROIs using the POS algorithm. Deepfakes cannot replicate biological heart-rate signals, making rPPG a strong physiological liveness indicator.

These two streams are fused via a **learned gating mechanism** that adaptively weights visual vs. physiological evidence per video — enabling the model to remain robust even when one signal is unreliable.

> **Key Insight:** Real faces have consistent, physiologically plausible blood-flow patterns (detected via rPPG). AI-generated faces do not — exposing them regardless of visual quality.

---

## 🧠 Model Architecture

```
Input Video
    │
    ├──► [Visual Branch]
    │       │
    │       ├── Face Detection (MediaPipe)
    │       ├── Multi-Clip Sampling (5 clips × 16 frames)
    │       ├── NesT-Small Backbone (pretrained ViT)
    │       ├── Temporal Transformer Encoder (2 layers, 8 heads)
    │       └── Visual Feature Vector (384-dim)
    │
    ├──► [rPPG Branch]
    │       │
    │       ├── Facial Landmark Detection (MediaPipe Face Mesh)
    │       ├── ROI Extraction (Forehead, Left Cheek, Right Cheek)
    │       ├── POS rPPG Signal Estimation + Bandpass Filter (0.7–4.0 Hz)
    │       ├── Sliding Window Feature Extraction
    │       └── 12-dim Feature Vector (BPM, SNR, Spectral Entropy, etc.)
    │
    └──► [Fusion Module]
            │
            ├── Visual Projection (384 → 128)
            ├── rPPG Projection (12 → 64 → 128)
            ├── Adaptive Gating: gate = σ(Linear([v, r]))
            ├── Fused: f = gate·v + (1−gate)·r
            └── Classification Head → REAL / FAKE
```

### Key Design Decisions

| Component | Choice | Rationale |
|---|---|---|
| Visual Backbone | NesT-Small (nested ViT) | Hierarchical attention captures both local artifacts and global inconsistencies |
| Temporal Modeling | Transformer Encoder (2L, 8H) | Models temporal inconsistencies across frames — missing in single-frame approaches |
| rPPG Algorithm | POS (Plane-Orthogonal-to-Skin) | Robust to illumination changes; computationally efficient for real-time use |
| Fusion | Learned Gating (Sigmoid Gate) | Adaptively trusts the more reliable signal per video — critical for cross-dataset robustness |
| Domain Adaptation | Gradient Reversal Layer | Trains visual features to be domain-invariant across FaceForensics++ manipulation types |

---

## 📊 Model Performance & Evaluation

The system was evaluated under two primary scenarios: **In-Distribution** (trained and tested on the same dataset) and **Cross-Dataset Generalization** (evaluated on entirely unseen manipulation techniques and datasets, which serves as the benchmark for real-world reliability).

### 1. In-Distribution Evaluation (FaceForensics++)
When trained and evaluated on the **FaceForensics++ (FF++)** dataset, the models achieved high precision by capturing dataset-specific compression and synthesis artifacts:

* **Visual Only Model (NesT-Temporal):** **98.7%** Accuracy
* **Fusion Model (Visual + rPPG):** **99.4%** Accuracy

> [!WARNING]
> While in-distribution models achieve near-perfect metrics (~99.4%), they suffer from severe overfitting to the dataset's specific GAN/diffusion artifacts. When we evaluated this FF++ only model on the unseen **Celeb-DF** dataset, its performance dropped to **58.0% Accuracy**, highlighting the critical need for a generalized model.

### 2. Cross-Dataset Generalization (Final Model)
Our **Final Model** incorporates domain-adversarial training (via a Gradient Reversal Layer) and robust physiological rPPG features. It was evaluated on **469 completely unseen videos** (Celeb-DF and other in-the-wild deepfakes):

| Model | Accuracy | AUC-ROC | F1-Score |
|---|---|---|---|
| Visual Only (NesT-Temporal) | 91.3% | 97.7% | 0.910 |
| **Fusion Model (Visual + rPPG - Final)** | **93.4%** | **97.8%** | **0.933** |

#### Confusion Matrix (Cross-Dataset, N=469):
```
                 Predicted Real   Predicted Fake
  Actual Real         221              10
  Actual Fake          21             217
```

* **High Precision for Deepfakes (95.6%):** Minimizes false negatives (letting fake videos pass as real).
* **Cross-Dataset Robustness:** The **97.8% AUC-ROC** on completely unseen video distributions proves that combining physiological liveness (rPPG) with temporal visual forensics prevents the model from relying on dataset-specific textures.

---

## 🌐 Web Application

A full-stack **Django** web application provides a production-ready interface for the detection system.

### Features

- 🎥 **Video Upload & Analysis** — Upload any video and receive a detailed prediction with confidence scores
- 👁️ **ROI Visualization** — Annotated frame showing detected face bounding box and rPPG regions (forehead, cheeks)
- 📈 **Detailed Metrics Dashboard** — Per-clip fake probabilities, rPPG signal quality, fusion gate weights, BPM estimates
- 👤 **User Authentication** — Sign up, login, and maintain a personal detection history
- 📋 **Detection History** — Full audit trail of past analyses per user
- 🔐 **Admin Panel** — Superuser dashboard with system-wide analytics and user management
- 🌐 **REST API** — JSON endpoint (`/detect/`) for programmatic access

### Detection Output

```json
{
  "label": "FAKE",
  "confidence": 0.9231,
  "fake_probability": 0.9231,
  "fusion_method": "gated_visual_rppg_fusion",
  "average_fusion_gate": 0.6142,
  "visual_stream_score": 0.8901,
  "rppg_stream_score": 0.7823,
  "rppg_features": {
    "bpm_mean": 72.4,
    "snr_forehead_mean": 1.23,
    "spectral_entropy_mean": 2.87,
    "window_success_ratio": 0.91
  }
}
```

---

## 📁 Project Structure

```
deepfake-detection/
│
├── manage.py                        # Django entry point
├── requirements.txt                 # Python dependencies
├── SETUP_GUIDE.md                   # Detailed setup instructions
│
├── config/                          # Django project settings & URL routing
│
├── detector/                        # Core Django app
│   ├── predict.py                   # ⭐ Main ML pipeline (inference)
│   │   ├── NestTemporal             #    Visual model (NesT + Temporal Transformer)
│   │   ├── VisualRPPGFusion         #    Fusion model with gated attention
│   │   ├── extract_rppg_features_from_video()  # rPPG signal processing
│   │   └── predict_video()          #    End-to-end inference function
│   ├── views.py                     # Django views (REST API + page routes)
│   ├── models.py                    # Detection history ORM model
│   ├── urls.py                      # URL routing
│   └── templates/                   # HTML templates (frontend)
│
├── models/
│   └── final_visual_rppg_fusion_best.pth  # 🔴 Trained model checkpoint (~159MB)
│
└── Evaluation Metrics/              # Experiment results & plots (Gitignored)
    ├── CROSSDATASET-GENERALISED-MODEL/    # Cross-dataset evaluation (main result)
    │   ├── ROC_FUSION_CROSSDATASET_GENERALISED.png
    │   └── CNM_FUSED_GENERALISED-CROSSDATASET.png
    └── FFPP_ONLY/                         # In-distribution evaluation

```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9–3.11
- GPU recommended (CUDA) — falls back to CPU automatically
- ~3GB disk space (model checkpoint + dependencies)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/deepfake-detection.git
cd deepfake-detection

# 2. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Apply database migrations
python manage.py migrate

# 5. (Optional) Create an admin superuser
python manage.py createsuperuser

# 6. Run the development server
python manage.py runserver
```

Open your browser and go to: **http://127.0.0.1:8000/**

> ⚠️ **Note:** The model checkpoint (`models/final_visual_rppg_fusion_best.pth`, ~159MB) must be present before starting the server. Download it separately if cloning from GitHub (see [Releases](../../releases)).

---

## 🔬 rPPG Feature Engineering

The rPPG pipeline extracts **12 physiological features** from three facial ROIs:

| Feature | Description |
|---|---|
| `bpm_mean` / `bpm_std` | Estimated heart rate (beats per minute) — consistency across ROIs |
| `peak_ratio_mean` / `_std` | Spectral peak-to-noise ratio in the cardiac band (0.7–4.0 Hz) |
| `roi_sync_mean` / `_std` | Cross-ROI signal correlation (real faces have high synchrony) |
| `snr_forehead_mean` | rPPG SNR at forehead — most reliable for real faces |
| `snr_left_mean` / `snr_right_mean` | Per-cheek rPPG signal quality |
| `spectral_entropy_mean` | Entropy of the cardiac-band spectrum (low = clean, high = noisy/fake) |
| `roi_invalid_gap` | Asymmetry in left-right cheek detection failure rates |
| `window_success_ratio` | Fraction of temporal windows with valid rPPG extraction |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Deep Learning** | PyTorch, TIMM (NesT-Small), Custom Transformer |
| **Computer Vision** | OpenCV, MediaPipe (Face Mesh + Detection) |
| **Signal Processing** | SciPy (Butterworth filter, Welch PSD), NumPy |
| **Web Framework** | Django 4.x |
| **Database** | SQLite (development) |
| **Frontend** | HTML/CSS/JavaScript (served via Django templates) |

---

## 📚 Research Background

This project builds on several key papers and methods:

- **NesT (Nested Transformers)** — [Liu et al., 2021](https://arxiv.org/abs/2105.12723) — Hierarchical vision transformer used as the visual backbone
- **POS rPPG** — [Wang et al., 2017](https://ieeexplore.ieee.org/document/7891476) — Plane-Orthogonal-to-Skin algorithm for non-contact heart rate estimation
- **FaceForensics++** — [Rössler et al., 2019](https://arxiv.org/abs/1901.08971) — Primary training dataset for deepfake detection benchmarking
- **Domain Adaptation via GRL** — [Ganin et al., 2015](https://arxiv.org/abs/1505.07818) — Gradient Reversal Layer for domain-invariant feature learning

---

## 🗺️ Future Work

- [ ] Real-time webcam/stream analysis
- [ ] Support for audio-visual deepfake detection (lip-sync analysis)
- [ ] Model compression (quantization/distillation) for edge deployment
- [ ] REST API with rate limiting and API key auth for production use
- [ ] Explainability module (GradCAM visualization on fake regions)

---

## 👤 Author

**Adithya Anil**  
AI/ML Engineer · [GitHub](https://github.com/YOUR_USERNAME) · [LinkedIn](https://linkedin.com/in/YOUR_PROFILE)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
<i>Built with ❤️ as a final-year project exploring the intersection of computer vision, signal processing, and AI safety.</i>
</div>
