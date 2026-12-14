# Tugas Besar Machine Learning (Part 1, Part 2, & Part 3)
## Prediksi Churn Pelanggan Telekomunikasi dengan Machine Learning

* **Nama:** Saif Fatih Dzunurain
* **NPM:** 202343501432
* **Kelas:** RR
* **Mata Kuliah:** Machine Learning
* **Tugas:** Tugas Besar ML-3

---

### Deskripsi Proyek
Proyek ini bertujuan memprediksi kemungkinan pelanggan telekomunikasi berhenti berlangganan (*Customer Churn*) menggunakan dataset **Telco Customer Churn (IBM / Kaggle)** yang terdiri dari 7.043 data pelanggan dan 21 atribut.

### Tahapan Pengerjaan
1. **Part 1 (Perumusan Masalah & Desain Sistem):** Identifikasi masalah bisnis, pemilihan metrik evaluasi utama (*F1-Score* dan *Recall* untuk menangani *imbalanced dataset*), serta perancangan arsitektur *pipeline*.
2. **Part 2 (EDA, Preprocessing, & Pemodelan):**
   * Pembersihan data (`TotalCharges`) dan pembagian data *Stratified Train-Test Split* (80:20).
   * Pembuatan `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
   * Pelatihan dan *Hyperparameter Tuning* (`GridSearchCV` 5-Fold) pada **Logistic Regression**, **Random Forest**, dan **XGBoost**.
   * Model terpilih: **Random Forest** (`Test F1-Score: 0.6318`, `ROC-AUC: 0.8438`, status: *Goodfit*).
3. **Part 3 (Deployment & Inferensi):**
   * Serialisasi model terbaik menggunakan `joblib` (`model_churn_rf.joblib`).
   * Pengujian inferensi pada data pelanggan baru.
   * Pembuatan antarmuka web interaktif berbasis **Gradio** (`app.py`).

### Cara Menjalankan Aplikasi Secara Lokal
1. Clone repositori ini:
   ```bash
   git clone [https://github.com/USERNAME_KAMU/Tugas-Besar-ML-Churn-Prediction.git](https://github.com/USERNAME_KAMU/Tugas-Besar-ML-Churn-Prediction.git)
   cd Tugas-Besar-ML-Churn-Prediction
