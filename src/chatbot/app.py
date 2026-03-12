import pandas as pd
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

symptoms_path = os.path.join(BASE_DIR, "Data", "Raw_Data", "chatbot", "symptoms.csv")
faq_path = os.path.join(BASE_DIR, "Data", "Raw_Data", "chatbot", "faq.csv")
doctors_path = os.path.join(BASE_DIR, "Data", "Raw_Data", "chatbot", "doctors.csv")

symptoms = pd.read_csv(symptoms_path)
faq = pd.read_csv(faq_path)
doctors = pd.read_csv(doctors_path)


def find_symptom(user_text):
    user_text = user_text.lower()

    for _, row in symptoms.iterrows():
        if row["symptom"] in user_text:
            return f"""
🩺 Department: {row['department']}
💡 Advice: {row['advice']}
"""
    return None


def find_faq(user_text):
    user_text = user_text.lower()

    for _, row in faq.iterrows():
        if row["question"] in user_text:
            return f"ℹ {row['answer']}"
    return None


def show_schedule(dept):
    result = doctors[doctors["department"].str.lower() == dept.lower()]

    if len(result) == 0:
        return "No doctors found for this department"

    return result.to_string(index=False)


def chatbot():
    print("\n🏥 AI Healthcare Assistant")
    print("Type your problem OR type 'exit'\n")

    while True:
        user = input("You: ").lower()

        if user == "exit":
            print("Bot: Take care! 👋")
            break

        # FAQ check
        faq_ans = find_faq(user)
        if faq_ans:
            print("Bot:", faq_ans)
            continue

        # Symptom check
        symptom_ans = find_symptom(user)
        if symptom_ans:
            print("Bot:", symptom_ans)

            # Ask schedule
            choice = input("Do you want doctor schedule? (yes/no): ")
            if choice.lower() == "yes":
                dept = symptom_ans.split("Department:")[1].split("\n")[0].strip()
                print(show_schedule(dept))
            continue

        # Manual schedule
        if "schedule" in user:
            dept = input("Enter department name: ")
            print(show_schedule(dept))
            continue

        print("Bot: Please describe symptom or ask hospital question.")


if __name__ == "__main__":
    chatbot()