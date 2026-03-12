#  AJR Hospital AI Dashboard

AI-powered healthcare analytics platform that helps hospitals analyze patient data, predict risks, and provide intelligent healthcare insights.

---

# 📌 Problem Statement

Hospitals generate large amounts of patient data daily.
However, traditional hospital systems cannot easily:

* Predict patient risk levels
* Estimate hospital stay duration
* Detect diseases from medical images
* Analyze patient feedback
* Extract insights from clinical notes

This project solves these problems using **Machine Learning, Deep Learning, and Generative AI models**.

---

# 🎯 Objectives

The main objectives of this project are:

* Predict **patient risk levels**
* Estimate **length of hospital stay**
* Perform **patient segmentation**
* Detect diseases from **X-ray images**
* Analyze **patient feedback sentiment**
* Extract insights from **clinical notes**
* Provide **AI healthcare chatbot**
* Display hospital analytics using a **dashboard**

---

# 🏗 System Architecture

```
User
 │
 │
Streamlit Dashboard
 │
 │
FastAPI Backend
 │
 ├── Machine Learning Models
 │
 ├── Deep Learning Models
 │
 └── Generative AI Models
```

---

# 🧠 AI Models Used

| Category         | Models                                             |
| ---------------- | -------------------------------------------------- |
| Machine Learning | Random Forest, Gradient Boosting, K-Means          |
| Deep Learning    | CNN (Image Diagnostics), LSTM (Sequence Modelling) |
| Generative AI    | Chatbot, Translator, Clinical Notes Extractor      |

---

# ⚙ Technologies Used

* Python
* Streamlit
* FastAPI
* Pandas
* NumPy
* Scikit-learn
* TensorFlow / PyTorch
* Transformers
* Matplotlib

---

# 📁 Project Folder Structure

```
AJR-Hospital-AI-Dashboard
│
├── backend
│   ├── main.py
│   └── translator.py
│
├── frontend
│   └── app.py
│
├── notebook
│   ├── machine_learning
│   ├── gen_ai
│   └── deep_learning
│
├── models
│   ├── risk.pkl
│   ├── los_model.pkl
│   ├── cluster.pkl
│   ├── association_rules.pkl
│   ├── lstm_icu_model.keras
│   ├── clinical_bert
│   └── sentiment_bert
│
├── src
│   ├── chatbot
│   ├── machine_learning
│   ├── cnn
│   ├── sentiment_analysis
│   ├── lstm
│   ├── clinical_bert
│   └── translator
│
├── requirements.txt
└── README.md

```
---

# 🚀 Features

* AI-powered hospital dashboard
* Patient risk prediction
* Length of stay prediction
* Patient segmentation
* X-ray disease detection
* ICU risk prediction
* Patient feedback sentiment analysis
* Clinical notes AI analysis
* Healthcare chatbot
* Medical language translator

---

# ❓ Why This Approach

Healthcare data contains complex patterns that traditional rule-based systems cannot detect.

Using **AI models** helps:

* Identify health risks early
* Automate diagnosis support
* Improve hospital decision making
* Analyze large medical datasets efficiently

---

# ⚠ Limitations

* Uses sample healthcare dataset
* Not connected to real hospital databases
* Chatbot knowledge is basic

---

# 🔮 Future Improvements

Future enhancements may include:

* Integration with hospital databases
* Electronic Health Records (EHR) integration
* Mobile healthcare application
* Advanced deep learning diagnostic models
* Multi-language AI chatbot

---


# Model and Dataset Download

Due to GitHub file size limits, trained models and datasets are not included in this repository.

Download the models and place them inside the models folder.

Example:

models/
 ├── risk.pkl
 ├── los_model.pkl
 ├── cluster.pkl
 ├── association_rules.pkl
 ├── lstm_icu_model.keras
 ├── clinical_bert/
 └── sentiment_bert/

Datasets used for training are not included.

You can use public healthcare datasets such as:

• MIMIC-IV  
• PhysioNet ICU dataset  

---

# ▶ How to Run the Project

Install dependencies

```
pip install -r requirements.txt
```

Start backend

```
uvicorn backend.main:app --reload
```

Run dashboard

```
streamlit run frontend/app.py
```

---

# 👨‍💻 Author

Augustin J.R
Data Science | AI | Healthcare Analytics