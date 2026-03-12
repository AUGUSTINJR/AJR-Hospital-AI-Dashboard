import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

symptoms_path = os.path.join(BASE_DIR, "Data", "Raw_Data", "chatbot", "symptoms.csv")
faq_path = os.path.join(BASE_DIR, "Data", "Raw_Data", "chatbot", "faq.csv")
doctors_path = os.path.join(BASE_DIR, "Data", "Raw_Data", "chatbot", "doctors.csv")

symptoms = pd.read_csv(symptoms_path)
faq = pd.read_csv(faq_path)
doctors = pd.read_csv(doctors_path)


def chatbot_reply(user_text):
    user_text = user_text.lower()

    # FAQ check
    for _, row in faq.iterrows():
        if row["question"] in user_text:
            return row["answer"]

    # Symptom check
    for _, row in symptoms.iterrows():
        if row["symptom"] in user_text:
            return f"Department: {row['department']} | Advice: {row['advice']}"

    return "Please describe symptom clearly."
