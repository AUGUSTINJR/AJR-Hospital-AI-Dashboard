from fastapi import FastAPI, UploadFile, File,Query,Request
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch
from typing import List
from keras.models import load_model
from backend.chatbot_engine import chatbot_reply
from backend.translator import translate_text
import math
from src.los_f import create_los_features
import os
from PIL import Image
import io
from fastapi.middleware.cors import CORSMiddleware
from src.clinical_test.predict import predict

app = FastAPI(title="HealthAI Hospital API")

#  BASE PATH 
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# LOAD MODELS 
risk_model = joblib.load(os.path.join(BASE_DIR,"Notebook","Machine_Learning","model","risk.pkl"))
scaler = joblib.load("models/los_scaler1.pkl")
scaler1 = joblib.load(os.path.join(BASE_DIR,"Notebook","Machine_Learning","model","scaler2.pkl"))
los_model = joblib.load(os.path.join(BASE_DIR,"models","los_model1.pkl"))
cluster_model = joblib.load(os.path.join(BASE_DIR,"models","cluster.pkl"))
cluster_scaler = joblib.load(os.path.join(BASE_DIR,"models","cluster_scaler.pkl"))
rules = joblib.load(os.path.join(BASE_DIR,"models","association_rules.pkl"))

cnn_model = load_model(os.path.join(BASE_DIR,"models","cnn_model.keras"))
lstm_model = load_model(os.path.join(BASE_DIR,"models","lstm_icu_model.keras"))

clinical_path = os.path.join(BASE_DIR, "models", "clinical_bert")
clinical_tokenizer = AutoTokenizer.from_pretrained(clinical_path)
clinical_model = AutoModelForSequenceClassification.from_pretrained(clinical_path)
clinical_model.eval()

sentiment_path = os.path.join(BASE_DIR, "models", "sentiment_bert")
sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_path)
sentiment_model = AutoModelForSequenceClassification.from_pretrained(sentiment_path)
sentiment_model.eval()

# INPUT FORMAT
class Data(BaseModel):
    features: list

class TextInput(BaseModel):
    text: str

class TranslateInput(BaseModel):
    text: str
    direction: str

class SequenceCSVInput(BaseModel):
    data: List[List[float]]

#  HOME 
@app.get("/")
def home():
    return {"message": "HealthAI API Running"}


# Risk Stratification
RISK_MAP = {
    0: "Low",
    1: "Medium",
    2: "High"}

@app.post("/predict-all")
def predict_all(data: dict):

    arr = np.array(data["features"]).reshape(1, -1)

    # 🔹 Apply scaling before prediction
    arr_scaled = scaler1.transform(arr)

    risk_pred = int(risk_model.predict(arr_scaled)[0])

    return {
        "risk_level": RISK_MAP[risk_pred]
    }

#  Length of Stay
@app.post("/predict-los")
def predict_los(data: dict):

    df = pd.DataFrame([data])
    df = create_los_features(df, training=False)
    features = [
        'age','gender','BMI','heart_rate','systolic_bp','diastolic_bp',
        'respiratory_rate','temperature','oxygen_saturation',
        'glucose','creatinine','icu_admission',
        'risk_level','high_glucose','high_bp','low_oxygen']
    
    prediction = los_model.predict(df[features])[0]

    return {
        "predicted_los_days": math.ceil(prediction)}

# Patient Segmentation
@app.post("/cluster")
def cluster(data: Data):

    arr = np.array(data.features).reshape(1,-1)
    arr_scaled = cluster_scaler.transform(arr)

    pred = cluster_model.predict(arr_scaled)[0]

    segment_names = {
        2: "Low Risk Stable Patients",
        0: "Moderate Risk Patients",
        3: "High Risk Critical Patients",
        1: "Long Stay Complex Cases"}

    return {
        "segment_number": int(pred),
        "segment_name": segment_names[int(pred)]}


# Medical Association
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
cluster_meaning = {
    "cluster_0": "Low Risk Stable Patient",
    "cluster_1": "Renal Dysfunction Risk",
    "cluster_2": "Moderate Metabolic Risk",
    "cluster_3": "Severe Cardio-Metabolic Risk"
}

term_mapping = {
    "long_stay": "Prolonged Hospitalization",
    "high_creatinine": "Kidney Dysfunction",
    "high_glucose": "Diabetes Risk",
    "high_bp": "Hypertension",
    "low_oxygen": "Respiratory Distress",
    "high_heart_rate": "Cardiac Stress"
}

@app.get("/association")
def get_association(
    bmi: float,
    systolic_bp: float,
    diastolic_bp: float,
    glucose: float,
    oxygen: float,
    heart_rate: float,
    creatinine: float
):

    patient_flags = []

    if bmi > 30:
        patient_flags.append("high_bmi")

    if systolic_bp > 140 or diastolic_bp > 90:
        patient_flags.append("high_bp")

    if glucose > 180:
        patient_flags.append("high_glucose")

    if oxygen < 92:
        patient_flags.append("low_oxygen")

    if heart_rate > 100:
        patient_flags.append("high_heart_rate")

    if creatinine > 1.3:
        patient_flags.append("high_creatinine")

    unique_patterns = set()
    matched_rules = []

    df = rules.copy()

    for _, row in df.iterrows():

        antecedent = set(row["antecedents"])

        if antecedent.issubset(set(patient_flags)):

            consequents = list(row["consequents"])
            readable_consequents = []

            for item in consequents:

                # Convert cluster to meaning
                if item in cluster_meaning:
                    readable_consequents.append(cluster_meaning[item])

                # Convert medical term
                elif item in term_mapping:
                    readable_consequents.append(term_mapping[item])

                else:
                    readable_consequents.append(item)

            pattern_str = f"{', '.join(sorted(antecedent))} → {', '.join(readable_consequents)}"

            if pattern_str not in unique_patterns:
                unique_patterns.add(pattern_str)

                matched_rules.append({
                    "pattern": pattern_str,
                    "confidence": round(row["confidence"] * 100, 2),
                    "lift": round(row["lift"], 2)
                })

    if matched_rules:
        matched_rules = sorted(matched_rules, key=lambda x: x["lift"], reverse=True)
        return [matched_rules[0]]

    return []

# Image preprocessing
def preprocess(img):

    img = img.resize((224,224))   # change if your training size different
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    return img

# Image Diagnosis API
@app.post("/image")
async def diagnose_image(file: UploadFile = File(...)):

    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")

    img = img.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img,axis=0)

    pred = cnn_model.predict(img)[0][0]

    if pred > 0.5:
        result = "Disease Detected"
        confidence = pred * 100
    else:
        result = "Normal"
        confidence = (1-pred) * 100

    return {
        "diagnosis": result,
        "confidence": round(float(confidence),2)
    }

#  Sequence Modelling
@app.post("/sequence_csv")
def sequence_csv(input_data: SequenceCSVInput):

    # Convert JSON back to DataFrame
    df = pd.DataFrame(input_data.data)

    # Drop non-feature columns if needed
    drop_cols = ["Time", "patient_id", "label"]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Ensure exactly 48 rows
    if len(df) < 48:
        return {"error": "CSV must contain at least 48 rows (timesteps)"}

    df = df.iloc[:48]

    arr = df.values.reshape(1, 48, -1)

    pred = lstm_model.predict(arr)

    risk = float(pred[0][0])

    return {"deterioration_risk": risk}

#  Sentiment Prediction (BERT)
@app.post("/sentiment")
def sentiment_predict(text: TextInput):
    inputs = sentiment_tokenizer(
        text.text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = sentiment_model(**inputs)

    pred = torch.argmax(outputs.logits, dim=1).item()
    return {"prediction": int(pred)}

#  Clinical Notes Classification
@app.post("/clinical")
def clinical_predict(data: TextInput):

    text = data.text.lower()

    # Simple rule-based insight extraction
    if "stable" in text or "normal" in text:
        status = "Stable"
        risk = "Low"
        recommendation = "Continue monitoring vitals"

    elif "fever" in text or "infection" in text:
        status = "Under Observation"
        risk = "Medium"
        recommendation = "Administer antibiotics and monitor temperature"

    elif "critical" in text or "icu" in text:
        status = "Critical"
        risk = "High"
        recommendation = "Immediate ICU monitoring required"

    else:
        status = "Unknown"
        risk = "Medium"
        recommendation = "Further medical evaluation needed"

    observation = text[:80]

    return {
        "patient_status": status,
        "key_observation": observation,
        "risk_level": risk,
        "recommendation": recommendation
    }

#  Smart Chatbot
@app.post("/smart_chatbot")
def smart_chatbot(text: TextInput):
    response = chatbot_reply(text.text)
    return {"reply": response}

# Translator
@app.post("/translator")
def translator(data: TranslateInput):
    result = translate_text(data.text, data.direction)
    return {"translation": result}
