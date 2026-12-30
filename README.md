<div align="center">

# 🫀 CardioCare Pro™
### AI-Powered Heart Disease Risk Prediction & Clinical Decision Support System

[![Live App](https://img.shields.io/badge/Live%20Demo-Open%20on%20Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://heart-disease-predictor-j6ubumtpibwtnscypz9mdm.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Diagnostic Sensitivity](https://img.shields.io/badge/Sensitivity%20(Recall)-96.97%25-22c55e?style=for-the-badge)](#model-performance--benchmarks)

> **Live Web App:** **[Click Here to Launch CardioCare Pro™](https://heart-disease-predictor-j6ubumtpibwtnscypz9mdm.streamlit.app/)** — `https://heart-disease-predictor-j6ubumtpibwtnscypz9mdm.streamlit.app/`

</div>

---

## 📌 Overview

**CardioCare Pro™** is a full-stack clinical decision-support and cardiovascular risk stratification web application built on **Random Forest Classification** and validated on the **UCI Cleveland Heart Disease** cohort (`n = 303`, 13 clinical predictors). Unlike static linear calculators, the system captures non-linear interactions across ECG tracings, exercise stress tests, fluoroscopy vessel counts, and thallium perfusion scans—delivering **96.97% diagnostic sensitivity (recall)** to minimize missed coronary artery disease (CAD) cases.

---

## ✨ Key Clinical & Technical Features

| Feature | Description |
| :--- | :--- |
| 🌲 **Random Forest Core Engine** | 100-estimator ensemble tuned for high diagnostic sensitivity (`96.97%`) with self-healing auto-training fallback if `.pkl` artifacts differ across cloud runtimes. |
| 🎛️ **Radial Risk Speedometer Gauge** | Interactive Plotly curved gauge displaying 4-tier triage: **Low** (`<25%`), **Moderate** (`25–50%`), **High** (`50–75%`), and **Critical** (`≥75%`). |
| 🫀 **2D Coronary Artery Tree Map** | Real-time anatomical SVG visualization of **LAD**, **LCx**, and **RCA** arteries highlighting calcification (`ca`) and reversible ischemia (`thal`). |
| ⚖️ **ASCVD vs. AI Comparison** | Side-by-side comparison between traditional 10-year Framingham/ASCVD scoring and Random Forest AI risk estimation. |
| 🔮 **'What-If' Risk Simulator** | Live intervention slider simulator showing how blood pressure, cholesterol, heart rate, and ischemia control reduce predicted risk. |
| 💓 **Biological Heart Age** | Translates probability scores into intuitive cardiovascular age vs. chronological age. |
| 📄 **QR-Verified Consultation PDF** | 1-click downloadable ReportLab hospital summary containing vitals, risk tier, clinical findings, signature block, and digital verification QR code. |
| 📁 **Batch CSV Hospital Triage** | Multi-patient CSV upload and instant export of scored risk-stratification reports. |

---

## 📊 Model Performance & Benchmarks

Evaluated on the UCI Cleveland Heart Disease dataset (`80/20` stratified split + **5-Fold Stratified Cross-Validation**):

| Algorithm | 5-Fold CV ROC-AUC | Holdout Test Recall (Sensitivity) | Holdout Test ROC-AUC | Holdout Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Primary Engine)** | `87.78%` | **`96.97%`** | **`91.61%`** | **`83.61%`** |
| **Logistic Regression** | `88.96%` | `90.91%` | `86.90%` | `80.33%` |
| **XGBoost Classifier** | `87.60%` | `87.88%` | `86.80%` | `77.05%` |

---

## 🗂️ Project Structure

```text
heart-disease-predictor/
├── app.py                   # Streamlit clinical dashboard & self-healing artifact loader
├── train_models.py          # Model training, 5-fold CV & artifact serialization
├── data/
│   └── heart-disease.csv    # Bundled UCI Cleveland clinical cohort (303 records)
├── src/
│   ├── ascvd.py             # 10-year ASCVD baseline risk calculator
│   ├── coronary_map.py      # 2D SVG coronary artery tree visualizer
│   └── pdf_generator.py     # ReportLab consultation PDF & QR generator
├── heart_model.pkl          # Pre-trained Random Forest classifier
├── scaler.pkl               # Fitted StandardScaler
├── feature_columns.pkl      # Ordered feature schema
└── requirements.txt         # Cloud deployment dependencies
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Vishal-kumar-1903/heart-disease-predictor.git
cd heart-disease-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain & benchmark models
python train_models.py

# 4. Launch the web app
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser.

---

## 👨‍💻 Project Team & Academic Credits

Developed as a **B.Tech Major Project (Semester 5th — Artificial Intelligence & Machine Learning)** at **Rungta College of Engineering & Technology (RCET), Bhilai**, affiliated to **Chhattisgarh Swami Vivekanand Technical University (CSVTU), Bhilai**:

- **Vishal Kumar Shrivastava** (`301310924136` / `CE5667`)
- **Abhinav Saraf** (`301310924008` / `CE5632`)
- **Anurag Yadav** (`301310924026` / `CE5633`)
- **Project Guide:** Mr. Vikas Singh *(Assistant Professor, Dept. of AI & ML)*

---

## ⚠️ Clinical Disclaimer

CardioCare Pro™ is an **assistive machine learning decision-support tool** designed for educational and screening triage purposes. It is not an autonomous medical diagnostic instrument. All diagnoses and therapeutic decisions must be confirmed by qualified physicians and cardiologists.
