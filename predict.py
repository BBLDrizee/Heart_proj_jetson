import joblib
import pandas as pd
import numpy as np

def get_user_input():
    print("\n--- Enter Patient Data ---")
    try:
        age = float(input("Age (e.g., 55): "))
        sex = int(input("Sex (1 = Male, 0 = Female): "))
        cp = int(input("Chest Pain Type (0-3): "))
        trestbps = float(input("Resting Blood Pressure in mm Hg (e.g., 120): "))
        chol = float(input("Serum Cholestoral in mg/dl (e.g., 240): "))
        fbs = int(input("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False): "))
        restecg = int(input("Resting ECG results (0-2): "))
        thalach = float(input("Maximum Heart Rate Achieved (e.g., 150): "))
        exang = int(input("Exercise Induced Angina (1 = Yes, 0 = No): "))
        oldpeak = float(input("ST depression induced by exercise (e.g., 1.5): "))
        slope = int(input("Slope of the peak exercise ST segment (0-2): "))
        ca = int(input("Number of major vessels colored by flourosopy (0-4): "))
        thal = int(input("Thalassemia (0-3): "))

        # Create a raw DataFrame with the exact column names from your CSV
        user_data = pd.DataFrame([[
            age, sex, cp, trestbps, chol, fbs, restecg, 
            thalach, exang, oldpeak, slope, ca, thal
        ]], columns=[
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
        ])
        return user_data
    except ValueError:
        print("\n[Error] Please enter valid numbers only.")
        return None

def main():
    # 1. Load the trained XGBoost model
    try:
        model = joblib.load('xgboost.pkl')
    except FileNotFoundError:
        print("Error: Could not find 'xgboost.pkl'. Make sure you ran 'python models/xgboost_model.py' first.")
        return
    
    # 2. Get the input
    raw_df = get_user_input()
    if raw_df is None:
        return
    
    # 3. Make the Prediction
    prediction = model.predict(raw_df)
    probability = model.predict_proba(raw_df)[0][1]

    # 4. Output the Result
    print("\n==============================================")
    if prediction[0] == 1:
        print(f"PREDICTION: Heart Disease Detected")
    else:
        print(f"PREDICTION: No Heart Disease Detected")
    
    # Show how confident the AI is in its prediction
    print(f"   Confidence Score: {probability:.2%}")
    print("==============================================\n")

if __name__ == "__main__":
    main()