import pandas as pd
def clean_data(df):
    # Missing values
    df['BMI'].fillna(df['BMI'].median(), inplace=True)
    df['glucose'].fillna(df['glucose'].median(), inplace=True)
    df['creatinine'].fillna(df['creatinine'].median(), inplace=True)

    # Invalid values
    df.loc[df['creatinine'] < 0, 'creatinine'] = df['creatinine'].median()
    df.loc[df['glucose'] < 0, 'glucose'] = df['glucose'].median()
    df.loc[df['respiratory_rate'] < 0, 'respiratory_rate'] = df['respiratory_rate'].median()


    # Datetime
    df['admission_date'] = pd.to_datetime(df['admission_date'])
    df['discharge_date'] = pd.to_datetime(df['discharge_date'])

    # Drop column
    if 'patient_id' in df.columns:
           df.drop(columns=['patient_id'], inplace=True)

    return df
