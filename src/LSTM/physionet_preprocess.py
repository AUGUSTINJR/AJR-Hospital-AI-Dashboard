import os
import pandas as pd

def load_outcomes(outcome_path):
    outcomes = pd.read_csv(outcome_path)

    outcomes.columns = outcomes.columns.str.strip().str.lower()

    return outcomes[["recordid", "in-hospital_death"]]

def process_patient_file(file_path, patient_id):
    df = pd.read_csv(file_path)
    df = df.pivot_table(
        index="Time",
        columns="Parameter",
        values="Value",
        aggfunc="mean")
    df = df.reset_index()
    df["patient_id"] = patient_id
    return df

def build_timeseries(set_a_path, outcome_path, save_path):
    outcomes = load_outcomes(outcome_path)
    all_patients = []

    for file in os.listdir(set_a_path):
        if not file.endswith(".txt"):
            continue

        pid = int(file.replace(".txt", ""))
        file_path = os.path.join(set_a_path, file)

        patient_df = process_patient_file(file_path, pid)

        label_row = outcomes[outcomes["recordid"] == pid]
        if label_row.empty:
            continue

        patient_df["label"] = label_row["in-hospital_death"].values[0]
        all_patients.append(patient_df)

    if len(all_patients) == 0:
        raise ValueError("No patient files processed")

    final_df = pd.concat(all_patients)
    final_df.to_csv(save_path, index=False)

    return final_df
