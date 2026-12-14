import joblib
import pandas as pd
import gradio as gr

# Memuat model yang sudah dilatih
loaded_model = joblib.load('model_churn_rf.joblib')

def antarmuka_prediksi(
    gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService,
    MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
    DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
    Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges
):
    input_data = pd.DataFrame([{
        'gender': gender,
        'SeniorCitizen': int(SeniorCitizen),
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': int(tenure),
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': float(MonthlyCharges),
        'TotalCharges': float(TotalCharges)
    }])
    
    pred = loaded_model.predict(input_data)[0]
    prob = loaded_model.predict_proba(input_data)[0][1]
    
    label = "⚠️ BERPOTENSI CHURN (BERHENTI)" if pred == 1 else "✅ PELANGGAN BERTAHAN (NO CHURN)"
    return f"{label}\nProbabilitas Churn: {prob*100:.2f}%"

demo = gr.Interface(
    fn=antarmuka_prediksi,
    inputs=[
        gr.Dropdown(['Male', 'Female'], label="Gender", value='Female'),
        gr.Radio([0, 1], label="Senior Citizen (0=Tidak, 1=Ya)", value=0),
        gr.Dropdown(['Yes', 'No'], label="Partner", value='No'),
        gr.Dropdown(['Yes', 'No'], label="Dependents", value='No'),
        gr.Slider(0, 72, step=1, label="Tenure (Bulan)", value=12),
        gr.Dropdown(['Yes', 'No'], label="Phone Service", value='Yes'),
        gr.Dropdown(['No', 'Yes', 'No phone service'], label="Multiple Lines", value='No'),
        gr.Dropdown(['DSL', 'Fiber optic', 'No'], label="Internet Service", value='Fiber optic'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Online Security", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Online Backup", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Device Protection", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Tech Support", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Streaming TV", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Streaming Movies", value='No'),
        gr.Dropdown(['Month-to-month', 'One year', 'Two year'], label="Contract", value='Month-to-month'),
        gr.Dropdown(['Yes', 'No'], label="Paperless Billing", value='Yes'),
        gr.Dropdown([
            'Electronic check', 'Mailed check',
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ], label="Payment Method", value='Electronic check'),
        gr.Number(label="Monthly Charges ($)", value=70.0),
        gr.Number(label="Total Charges ($)", value=840.0),
    ],
    outputs=gr.Textbox(label="Hasil Prediksi Model"),
    title="Sistem Prediksi Telco Customer Churn - Tugas Besar ML-3",
    description="Nama: Saif Fatih Dzunurain | NPM: 202343501432 | Kelas: RR"
)

if __name__ == "__main__":
    demo.launch()
