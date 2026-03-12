import streamlit as st
import pandas as pd
import requests
import numpy as np
import os
from PIL import Image

st.set_page_config(layout="wide")

API = "http://127.0.0.1:8000"

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    current_dir = os.path.dirname(__file__)
    logo_path = os.path.join(current_dir, "logo.jpeg")

    logo = Image.open(logo_path)
    st.image(logo, width=150)

    st.markdown("<h1 style='text-align:center;'>AJR Hospital Login</h1>", unsafe_allow_html=True)

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "ajr_admin" and password == "ajr@ai_hospital":
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Invalid Login")

    st.stop()

# MENU SESSION 

if "menu" not in st.session_state:
    st.session_state.menu = "Dashboard"

modules = [
    "Dashboard",
    "Risk Stratification",
    "Length of Stay days",
    "Patient Segmentation",
    "Medical Association",
    "Image Diagnostics",
    "Sequence Modelling",
    "Sentiment Chatbot",
    "Medical Notes Extractor",
    "Healthcare Chatbot",
    "Translator",
    "Contacts"
]

st.sidebar.title("AJR AI Tools")

menu = st.sidebar.radio(
    "Select Module",
    modules,
    index=modules.index(st.session_state.menu)
)

st.session_state.menu = menu

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

#  DASHBOARD 

if menu == "Dashboard":

    current_dir = os.path.dirname(__file__)
    logo_path = os.path.join(current_dir, "logo.jpeg")
    logo = Image.open(logo_path)

    st.image(logo, width=150)

    st.markdown("<h1 style='text-align:center;'>AJR Hospital</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align:center;'>Reliable Healthcare AI Dashboard</h4>", unsafe_allow_html=True)

    st.markdown("---")

    col1,col2,col3 = st.columns(3)

    with col1:
        if st.button("Risk Stratification"):
            st.session_state.menu="Risk Stratification"
            st.rerun()

    with col2:
        if st.button("Length of Stay"):
            st.session_state.menu="Length of Stay days"
            st.rerun()

    with col3:
        if st.button("Patient Segmentation"):
            st.session_state.menu="Patient Segmentation"
            st.rerun()

    col4,col5,col6 = st.columns(3)

    with col4:
        if st.button("Medical Association"):
            st.session_state.menu="Medical Association"
            st.rerun()

    with col5:
        if st.button("Image Diagnostics"):
            st.session_state.menu="Image Diagnostics"
            st.rerun()

    with col6:
        if st.button("Sequence Modelling"):
            st.session_state.menu="Sequence Modelling"
            st.rerun()

    col7,col8,col9 = st.columns(3)

    with col7:
        if st.button("Sentiment Chatbot"):
            st.session_state.menu="Sentiment Chatbot"
            st.rerun()

    with col8:
        if st.button("Medical Notes Extractor"):
            st.session_state.menu="Medical Notes Extractor"
            st.rerun()

    with col9:
        if st.button("Healthcare Chatbot"):
            st.session_state.menu="Healthcare Chatbot"
            st.rerun()

    col10,col11,col12 = st.columns(3)

    with col10:
        if st.button("Translator"):
            st.session_state.menu="Translator"
            st.rerun()

    with col11:
        if st.button("Contacts"):
            st.session_state.menu="Contacts"
            st.rerun()

    st.markdown("---")

    st.subheader("Hospital Analytics")

    data = pd.DataFrame({
        "Patients":[10,20,30,25,40,35],
        "Day":["Mon","Tue","Wed","Thu","Fri","Sat"]
    })

    st.line_chart(data.set_index("Day"))

    chart_data = pd.DataFrame({
        "Risk Level":[30,40,20],
        "Type":["Low","Medium","High"]
    })

    st.bar_chart(chart_data.set_index("Type"))

#  RISK STRATIFICATION 

elif menu == "Risk Stratification":

    st.title("Risk Stratification")

    age = st.number_input("Age")
    BMI = st.number_input("BMI")
    heart_rate = st.number_input("Heart Rate")
    systolic_bp = st.number_input("Systolic BP")
    diastolic_bp = st.number_input("Diastolic BP")
    respiratory_rate = st.number_input("Respiratory Rate")
    temperature = st.number_input("Temperature")
    oxygen_saturation = st.number_input("Oxygen Saturation")
    glucose = st.number_input("Glucose")
    creatinine = st.number_input("Creatinine")
    length_of_stay_days = st.number_input("Length of Stay (Days)")

    if st.button("Predict All Outcomes"):

        res = requests.post(
            f"{API}/predict-all",
            json={"features":[
                age,BMI,heart_rate,systolic_bp,
                diastolic_bp,respiratory_rate,
                temperature,oxygen_saturation,
                glucose,creatinine,length_of_stay_days
            ]}
        ).json()

        st.success("Prediction Result")
        st.write("Overall Risk Level:",res["risk_level"])

#  LENGTH OF STAY

elif menu == "Length of Stay days":

    st.title("LOS Prediction")

    age = st.number_input("Age")
    gender = st.selectbox("Gender",["Male","Female"])
    BMI = st.number_input("BMI")
    heart_rate = st.number_input("Heart Rate")
    systolic_bp = st.number_input("Systolic BP")
    diastolic_bp = st.number_input("Diastolic BP")
    respiratory_rate = st.number_input("Respiratory Rate")
    temperature = st.number_input("Temperature")
    oxygen_saturation = st.number_input("Oxygen Saturation")
    glucose = st.number_input("Glucose")
    creatinine = st.number_input("Creatinine")
    icu_admission = st.selectbox("ICU Admission",[0,1])
    risk_level = st.selectbox("Risk Level",["Low","Medium","High"])

    if st.button("Predict"):

        data = {
            "age":age,
            "gender":gender,
            "BMI":BMI,
            "heart_rate":heart_rate,
            "systolic_bp":systolic_bp,
            "diastolic_bp":diastolic_bp,
            "respiratory_rate":respiratory_rate,
            "temperature":temperature,
            "oxygen_saturation":oxygen_saturation,
            "glucose":glucose,
            "creatinine":creatinine,
            "icu_admission":icu_admission,
            "risk_level":risk_level
        }

        res = requests.post(f"{API}/predict-los",json=data).json()

        st.success(f"Predicted LOS: {res['predicted_los_days']} days")

# CLUSTER
elif menu == "Patient Segmentation":

    st.title("Patient Segmentation")

    age = st.number_input("Age")
    BMI = st.number_input("BMI")
    heart_rate = st.number_input("Heart Rate")
    systolic_bp = st.number_input("Systolic BP")
    diastolic_bp = st.number_input("Diastolic BP")
    glucose = st.number_input("Glucose")
    creatinine = st.number_input("Creatinine")
    oxygen_saturation = st.number_input("Oxygen Saturation")
    respiratory_rate = st.number_input("Respiratory Rate")
    length_of_stay_days = st.number_input("Length of Stay")

    if st.button("Predict Segment"):

        res = requests.post(
            f"{API}/cluster",
            json={
                "features":[
                    age,BMI,heart_rate,systolic_bp,
                    diastolic_bp,glucose,creatinine,
                    oxygen_saturation,respiratory_rate,
                    length_of_stay_days
                ]
            }
        ).json()

        st.success(f"###  Segment: {res['segment_name']}")

#  ASSOCIATION
elif menu == "Medical Association":

    st.subheader(" Personalized Risk Pattern Analysis")

    
    bmi = st.number_input("BMI", min_value=0.0)
    sbp = st.number_input("Systolic BP", min_value=0.0)
    dbp = st.number_input("Diastolic BP", min_value=0.0)
    glucose = st.number_input("Glucose", min_value=0.0)
    oxygen = st.number_input("Oxygen Saturation", min_value=0.0)
    heart_rate = st.number_input("Heart Rate", min_value=0.0)
    creatinine = st.number_input("Creatinine", min_value=0.0)


    if st.button("Analyze Pattern"):

        response = requests.get(
            f"{API}/association",
            params={
                "bmi": bmi,
                "systolic_bp": sbp,
                "diastolic_bp": dbp,
                "glucose": glucose,
                "oxygen": oxygen,
                "heart_rate": heart_rate,
                "creatinine": creatinine
            }
        )

        if response.status_code == 200:

            data = response.json()

            if len(data) == 0:
                st.success(" No High-Risk Pattern Matched")
            else:
                rule = data[0]

                st.markdown(f"""
                ###  Matched Clinical Pattern

                **{rule['pattern']}**

                 Confidence: {rule['confidence']}%  
                 Lift: {rule['lift']}
                """)

        else:
            st.error(" Backend connection failed")

#  IMAGE DIAGNOSTICS 

elif menu == "Image Diagnostics":

    st.title("Chest X-ray Disease Detection")

    uploaded_file = st.file_uploader(
        "Upload Chest X-ray",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        st.image(uploaded_file, caption="Uploaded X-ray", use_column_width=True)

        if st.button("Analyze"):

            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type
                )
            }

            res = requests.post(f"{API}/image", files=files)

            result = res.json()

            st.success("Diagnosis Result")

            st.write("Diagnosis:", result["diagnosis"])
            st.write("Confidence:", result["confidence"], "%")

            if result["diagnosis"] == "Disease Detected":

                st.error("Disease detected in X-ray")

                st.write("Possible diseases may include:")

                diseases = [
                    "Pneumonia",
                    "Effusion",
                    "Atelectasis",
                    "Mass",
                    "Nodule",
                    "Fibrosis",
                    "Emphysema",
                    "Edema",
                    "Consolidation"
                ]

                for d in diseases:
                    st.write("-", d)

            else:
                st.success("No disease detected (Normal X-ray)")

 #  SEQUENCE 
elif menu == "Sequence Modelling":

    st.subheader("Upload ICU Patient Time-Series CSV")

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.write("Preview of Uploaded Data:")
        st.dataframe(df.head())

        if st.button("Predict Deterioration"):

            import numpy as np

            # Convert to numpy array
            arr = df.values

            # Clean NaN / Inf values
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

            res = requests.post(
                f"{API}/sequence_csv",
                json={"data": arr.tolist()}
            )

            result = res.json()

            if "deterioration_risk" in result:

                risk = result["deterioration_risk"]

                st.metric("Deterioration Risk Score", f"{risk:.2%}")

                if risk > 0.7:
                    st.error("🔴 High Risk – Immediate Attention Required")
                elif risk > 0.4:
                    st.warning("🟠 Moderate Risk – Monitor Closely")
                else:
                    st.success("🟢 Low Risk – Stable")

            else:
                st.error("Prediction Failed")

#  SENTIMENT 
elif menu== "Sentiment Chatbot":
    text = st.text_input("Enter feedback")

    if st.button("Analyze"):
        res = requests.post(f"{API}/sentiment", json={"text": text}).json()
        prediction = res["prediction"]

        if prediction == 0:
            st.error("🔴 Negative Feedback")
        elif prediction == 1:
            st.success("🟢 Positive Feedback")
        else:
            st.warning("⚪ Neutral Feedback")

#  CLINICAL NOTES
elif menu=="Medical Notes Extractor":

    st.subheader("Clinical Notes Insight Generator")

    text = st.text_area("Enter clinical notes")

    if st.button("Extract Insights"):

        res = requests.post(
            f"{API}/clinical",
            json={"text": text}
        )

        data = res.json()

        st.success("Clinical Insights Generated")

        st.write("**Patient Status:**", data["patient_status"])
        st.write("**Key Observation:**", data["key_observation"])
        st.write("**Risk Level:**", data["risk_level"])
        st.write("**Recommendation:**", data["recommendation"])

#  CHATBOT
elif menu=="Healthcare Chatbot":
    text=st.text_input("Ask question")
    if st.button("Ask"):
        res=requests.post(f"{API}/smart_chatbot",json={"text":text}).json()
        st.success(res["reply"])

# - TRANSLATOR 
elif menu=="Translator":
    text=st.text_input("Enter text")
    direction = st.selectbox("Direction",["en-fr","fr-en"])

    if st.button("Translate"):
        res=requests.post(
            f"{API}/translator",
            json={"text":text,"direction":direction}
        ).json()
        st.success(res["translation"])

#  CONTACTS

elif menu == "Contacts":

    st.title("Contact Information")

    st.markdown("""
    **AJR Hospital**

    Address: Madurai, Tamil Nadu  
    Phone: +91 91234 91234  
    Email: support@ajrhospital.com  

    Emergency: 108
    """)

#  FOOTER 

st.markdown("---")

st.markdown(
"""
<div style='text-align:center'>
© 2026 AJR Hospital AI Platform  
Reliable Healthcare | AI Powered Diagnostics
</div>
""",
unsafe_allow_html=True
)

