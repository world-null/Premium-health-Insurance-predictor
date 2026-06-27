import pandas as pd
from joblib import load


model_rest= load("artifacts\model_rest.joblib")
model_young= load("artifacts\model_young.joblib")
scaler_rest= load("artifacts\scaler_rest.joblib")
scaler_young= load("artifacts\scaler_young.joblib")


RISK_SCORES = {
    "diabetes": 6,
    "heart disease": 8,
    "high blood pressure": 6,
    "thyroid": 5,
    "no disease": 0,
    "none": 0
}

INSURANCE_PLAN_ENCODING = {'Bronze': 1, 'Silver': 2, 'Gold': 3}

EXPECTED_COLUMNS = [
    'age', 'number_of_dependants', 'income_lakhs', 'insurance_plan', 'genetical_risk', 'normalized_risk_score',
    'gender_Male', 'region_Northwest', 'region_Southeast', 'region_Southwest', 'marital_status_Unmarried',
    'bmi_category_Obesity', 'bmi_category_Overweight', 'bmi_category_Underweight', 'smoking_status_Occasional',
    'smoking_status_Regular', 'employment_status_Salaried', 'employment_status_Self-Employed'
]

def calculate_normalized_risk(medical_history):
    diseases = medical_history.lower().split(" & ")
    total_risk_score = sum(RISK_SCORES.get(disease.strip(), 0) for disease in diseases)
    return total_risk_score / 14.0

def preprocess_input(input_dict):
    encoded_data = {col: 0 for col in EXPECTED_COLUMNS}

    encoded_data['age'] = input_dict.get('Age', 18)
    encoded_data['number_of_dependants'] = input_dict.get('Number of Dependants', 0)
    encoded_data['income_lakhs'] = input_dict.get('Income in Lakhs', 0)
    encoded_data['genetical_risk'] = input_dict.get('Genetical Risk', 0)
    encoded_data['insurance_plan'] = INSURANCE_PLAN_ENCODING.get(input_dict.get('Insurance Plan'), 1)

    categorical_mappings = [
        ('Gender', 'gender_{}'),
        ('Region', 'region_{}'),
        ('Marital Status', 'marital_status_{}'),
        ('BMI Category', 'bmi_category_{}'),
        ('Smoking Status', 'smoking_status_{}'),
        ('Employment Status', 'employment_status_{}')
    ]
    
    for input_key, col_template in categorical_mappings:
        val = input_dict.get(input_key)
        if val:
            target_col = col_template.format(val)
            if target_col in encoded_data:
                encoded_data[target_col] = 1

    encoded_data['normalized_risk_score'] = calculate_normalized_risk(input_dict.get('Medical History', 'no disease'))

    df = pd.DataFrame([encoded_data])
    df = handle_scaling(input_dict.get('Age', 18), df)
    return df

def handle_scaling(age, df):
    scaler_object = scaler_young if age <= 25 else scaler_rest
    cols_to_scale = scaler_object.get('cols_to_scale', scaler_object.get('cols_to_scal'))
    scaler = scaler_object['scaler']

    df['income_level'] = None 
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    df.drop('income_level', axis='columns', inplace=True)

    return df
def predict(input_dict):
    input_df = preprocess_input(input_dict)

    if input_dict['Age'] <= 25:
        prediction = model_young.predict(input_df)
    else:
        prediction = model_rest.predict(input_df)

    return int(prediction[0])