# GPS Spoofing Detection Using Machine Learning

**Multi-Layer Cybersecurity Approach | 99.97% Accuracy | Real-Time Detection**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🛰️ Overview

GPS spoofing is a cyber attack where fake GPS signals deceive receivers into calculating false positions. This project implements a **real-time detection system** using:

- **Layer 1 – Prevention:** OSNMA-style signature verification, multi‑constellation cross‑check (GPS/Galileo/GLONASS), and impossible movement detection (>100 m/s or >500m jump)
- **Layer 2 – Detection:** XGBoost machine learning classifier trained on 58,621 GPS samples, achieving **99.97% accuracy** and **99.96% F1 score**

## 🎯 Key Features

- ✅ **Real-time GPS streaming** via UDP (works with Sensa Gram app on phone)
- ✅ **Interactive GUI** (Tkinter) and **command‑line interface**
- ✅ **Prevention mechanisms** that block obvious attacks before ML processing
- ✅ **Zero hardware cost** – pure software solution
- ✅ **Complete pipeline** from data cleaning to model deployment

## 📊 Performance

| Model | Accuracy | F1 Score | ROC AUC |
|-------|----------|----------|---------|
| Random Forest | 99.69% | 99.69% | — |
| **XGBoost** | **99.97%** | **99.96%** | **1.0000** |

## 🧪 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/GPS-Spoofing-Detection.git
cd GPS-Spoofing-Detection# GPS-Spoofing
