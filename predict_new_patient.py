# predict_new_patient.py
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load saved objects
model = joblib.load('model/cancer_model_rf.pkl')  # Your trained Random Forest
scaler = joblib.load('model/scaler.pkl')          # Fitted scaler
feature_cols = joblib.load('model/feature_cols.pkl')  # ['mean', 'std', 'correlation coefficient', 'skew', 'U']

print("=== Breast Cancer Prediction Tool ===")
print("Enter the mammogram analysis values below (from imaging software or doctor report).")
print("We'll guide you through each one.\n")

# === INTERACTIVE INPUT FOR NEW PATIENT ===
# Dictionary to hold user inputs
new_patient = {}

prompt = "Enter Patient Name: "
value = input(prompt)
patient_name = value
prompt = "Enter Patient ID: "
value =input(prompt)
patient_id = value
# Prompt for each feature with friendly explanations
for col in feature_cols:
    if col == 'mean':
        prompt = "Average brightness/intensity of the tissue region (typically 20-100): "
    elif col == 'std':
        prompt = "Variation/roughness in tissue texture (typically 40-90): "
    elif col == 'correlation coefficient':
        prompt = "Pixel smoothness correlation (usually 0.999-1.000): "
    elif col == 'skew':
        prompt = "Asymmetry in brightness distribution (typically 100k-500k): "
    elif col == 'U':
        prompt = "Uniformity/evenness of the region (typically 0.1-0.5): "
    else:
        prompt = f"Value for '{col}' (numeric): "
    
    try:
        value = float(input(prompt))
        new_patient[col] = value
    except ValueError:
        print("Invalid input! Using default 0.0. Please enter a number.")
        new_patient[col] = 0.0

print("\nThanks! Analyzing the data...")

# Convert to DataFrame
patient_df = pd.DataFrame([new_patient])

# Reorder to match training columns (handles any order mismatch)
patient_df = patient_df[feature_cols]

# Scale using the same scaler
patient_scaled = scaler.transform(patient_df)

# Predict
prediction = model.predict(patient_scaled)[0]
probability = model.predict_proba(patient_scaled)[0]

# Decode: 0 = Benign (B), 1 = Malignant (M)
label = 'Malignant (M)' if prediction == 1 else 'Benign (B)'
prob_malignant = probability[1] * 100  # Probability of class 1 (M)
prob_benign = 100 - prob_malignant     # Probability of class 0 (B)

# === RESULT ===
print("\n=== PREDICTION RESULT ===")
print(f"Diagnosis: **{label}**")
print(f"Probability of Malignant: {prob_malignant:.2f}%")
print(f"Probability of Benign: {prob_benign:.2f}%")

if prob_malignant > 70:
    print("High risk — recommend immediate biopsy and follow-up!")
elif prob_malignant > 50:
    print("Moderate risk — suggest additional tests.")
else:
    print("Low risk — monitor as needed.")

# === VISUALIZE RESULT IN CHART ===
# Create a pie chart showing probabilities
labels = ['Benign (B)', 'Malignant (M)']
sizes = [prob_benign, prob_malignant]
colors = ['#4CAF50', '#F44336']  # Green for Benign, Red for Malignant
explode = (0.1, 0) if prediction == 1 else (0, 0.1)  # Explode the predicted slice

plt.figure(figsize=(8, 6))
plt.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
        shadow=True, startangle=90)
plt.title(f'Breast Cancer Prediction: {label}\n(Probability Breakdown)', fontsize=14, fontweight='bold')
plt.axis('equal')  # Equal aspect ratio ensures pie is circular

# Save and show the chart
plt.savefig('results/prediction_chart_'+patient_name+'_'+patient_id+'.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nChart saved as 'prediction_chart.png'")

# === FEATURE IMPORTANCE CHART ===
importances = model.feature_importances_
imp_df = pd.DataFrame({'Feature': feature_cols, 'Importance': importances})
imp_df = imp_df.sort_values('Importance', ascending=True)

# Print table
print("\n=== FEATURE IMPORTANCE ===")
print("(This shows which mammogram stats influenced the prediction most)")
print(imp_df.to_string(index=False, float_format='%.3f'))

# Plot horizontal bar chart


print("Feature importance chart saved as 'feature_importance.png'")