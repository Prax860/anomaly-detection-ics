# 🔍 SWaT ICS Anomaly Detection System

An intelligent anomaly detection system for Industrial Control Systems (ICS) using deep learning. Built specifically for the **Secure Water Treatment (SWaT)** dataset, this project implements LSTM and Hybrid CNN-LSTM Autoencoders to detect cyber-attacks on critical infrastructure.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Models](#models)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

Industrial Control Systems are critical infrastructures that manage essential services like water treatment, power grids, and manufacturing. This project focuses on detecting anomalies and cyber-attacks in the SWaT (Secure Water Treatment) testbed using reconstruction-based deep learning models.

### What is SWaT?

The Secure Water Treatment (SWaT) testbed is a scaled-down water treatment plant operated by iTrust, Singapore University of Technology and Design. The dataset contains sensor readings from normal operations and various attack scenarios.

## ✨ Features

- **Data Preprocessing Pipeline**: Automated cleaning, scaling, and sliding window creation
- **Dual Model Architecture**: LSTM Autoencoder + Hybrid CNN-LSTM Autoencoder
- **Memory-Optimized Training**: Uses memory-mapped arrays for large datasets
- **Interactive Dashboard**: Real-time visualization with adjustable thresholds
- **REST API**: FastAPI-based service for inference

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Data Preprocessing                        │
│  CSV Data → Clean → Scale → Sliding Windows → .npy files    │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    Model Training                            │
│       LSTM Autoencoder  |  Hybrid CNN-LSTM Autoencoder      │
│            Encoder → Latent Space → Decoder                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                   Anomaly Detection                          │
│    Reconstruction Error → Threshold → Anomaly Labels         │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                   Visualization                              │
│              Streamlit Dashboard + FastAPI                   │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA (optional, for GPU acceleration)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/swat-anomaly-detection.git
   cd swat-anomaly-detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download SWaT Dataset**
   
   Place the SWaT dataset files in the `anomaly-detection-ics/data/` directory:
   - `normal.csv` - Normal operation data
   - `attack.csv` - Attack scenario data

## 💻 Usage

### 1. Data Preprocessing

Run the preprocessing pipeline to clean and prepare the data:

```bash
python anomaly-detection-ics/notebooks/main.py
```

This will:
- Load and clean the raw CSV data
- Scale features using MinMaxScaler
- Create sliding windows (window size: 30)
- Save processed data as `.npy` files

### 2. Model Training

Train the LSTM and Hybrid CNN-LSTM Autoencoders:

```bash
python anomaly-detection-ics/models/lstm.py
```

Training parameters:
- Window Size: 30
- Batch Size: 64
- Hidden Dimension: 64
- Latent Dimension: 32
- Epochs: 10

### 3. Launch Dashboard

Start the Streamlit dashboard for visualization:

```bash
streamlit run app.py
```

The dashboard allows you to:
- Visualize reconstruction errors
- Adjust anomaly detection threshold
- View detected anomalies in real-time

### 4. Start API Server (Optional)

```bash
uvicorn anomaly-detection-ics.api.server:app --reload
```

## 📁 Project Structure

```
swat-anomaly-detection/
│
├── app.py                          # Streamlit dashboard
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
└── anomaly-detection-ics/
    │
    ├── api/
    │   └── server.py               # FastAPI server
    │
    ├── data/
    │   ├── normal.csv              # Normal operation data
    │   ├── attack.csv              # Attack scenario data
    │   └── merged.csv              # Combined dataset
    │
    ├── models/
    │   └── lstm.py                 # LSTM & Hybrid CNN models
    │
    ├── notebooks/
    │   └── main.py                 # Data preprocessing pipeline
    │
    ├── processed/
    │   ├── X_train.npy             # Training windows
    │   ├── X_test.npy              # Test windows
    │   ├── train_errors.npy        # Training reconstruction errors
    │   └── test_errors.npy         # Test reconstruction errors
    │
    └── llm/                        # LLM integration (future)
```

## 🧠 Models

### LSTM Autoencoder

```
Input (seq_len, n_features)
    ↓
LSTM Encoder (hidden_dim=64)
    ↓
Latent Space (latent_dim=32)
    ↓
LSTM Decoder (n_features)
    ↓
Output (seq_len, n_features)
```

### Hybrid CNN-LSTM Autoencoder

```
Input (seq_len, n_features)
    ↓
Conv1D Layer (kernel=3, padding=1)
    ↓
LSTM Encoder (hidden_dim=64)
    ↓
Latent Space (latent_dim=32)
    ↓
LSTM Decoder (n_features)
    ↓
Output (seq_len, n_features)
```

## 📊 Results

The models detect anomalies using reconstruction error:

- **Threshold Calculation**: `mean + k × std` (default k=3)
- **Anomaly Detection**: Data points with reconstruction error > threshold are flagged

The dashboard provides:
- Real-time reconstruction error visualization
- Adjustable threshold multiplier (1.0 - 6.0)
- Total anomaly count

## 🔧 Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `WINDOW_SIZE` | 30 | Sliding window size |
| `BATCH_SIZE` | 64 | Training batch size |
| `hidden_dim` | 64 | LSTM hidden dimension |
| `latent_dim` | 32 | Latent space dimension |
| `epochs` | 10 | Training epochs |
| `learning_rate` | 1e-3 | Adam optimizer LR |

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [iTrust Labs](https://itrust.sutd.edu.sg/) for the SWaT dataset
- Singapore University of Technology and Design (SUTD)

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

⭐ Star this repo if you find it helpful!
