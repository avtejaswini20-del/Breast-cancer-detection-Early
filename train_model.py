# ------------------------------------------------------------
# Breast-cancer classification – Python 3.14 compatible
# ------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from build_models import build_models
from evaluate import evaluate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import joblib

# ------------------------------------------------------------------
# 1. Load & inspect data
# ------------------------------------------------------------------
df = pd.read_csv('dataset/cancer1_data.csv')

print(df.head(7))
print("Shape :", df.shape)
print("\nLabel distribution:")
print(df['label'].value_counts())

# ------------------------------------------------------------------
# 2. Visualise class balance
# ------------------------------------------------------------------
sns.set(style="whitegrid")
plt.figure(figsize=(6, 4))
sns.countplot(x='label', data=df)
plt.title('Label vs Count')
plt.tight_layout()
plt.savefig('results/graph1_label&count.png')
plt.show()

# ------------------------------------------------------------------
# 3. Encode the target column
# ------------------------------------------------------------------
# Assuming the target column is called 'label' (e.g., 'B'/'M')
le = LabelEncoder()
df['label'] = le.fit_transform(df['label'])   # B → 0, M → 1 (or vice-versa)

print("\nEncoded target (first 10 rows):")
print(df['label'].head(10))

# ------------------------------------------------------------------
# 4. Pair-plot of the first 5 features (adjust columns as needed)
# ------------------------------------------------------------------
# Choose the feature columns you want to visualise.
# Here we take columns 2-6 (index 1 is the encoded label).
feature_cols = df.columns[2:7]                 # adjust if your CSV differs
pair_df = df[[*feature_cols, 'label']]

sns.pairplot(pair_df, hue='label', diag_kind='kde')
plt.suptitle('Feature relationships (hue = label)', y=1.02)
plt.tight_layout()
plt.savefig('results/relationship_pairplot.png')
plt.show()

# ------------------------------------------------------------------
# 5. Prepare X (features) and y (target)
# ------------------------------------------------------------------
X = df.loc[:, feature_cols].values   # same columns as above
y = df['label'].values

# ------------------------------------------------------------------
# 6. Train / test split
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)

# ------------------------------------------------------------------
# 7. Feature scaling – **fit on train only**
# ------------------------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)          # <-- important!

# ------------------------------------------------------------------
# 8. Model factory
# ------------------------------------------------------------------

models = build_models(X_train, y_train)

# ------------------------------------------------------------------
# 9. Evaluate each model on the test set
# ------------------------------------------------------------------

for idx, (model, name) in enumerate(zip(models,
                                        ["Logistic Regression",
                                         "Decision Tree",
                                         "Random Forest"])):
    evaluate(model, X_test, y_test, name)

# ------------------------------------------------------------------
# 10. Random-Forest predictions (example)
# ------------------------------------------------------------------
rf = models[2]
rf_pred = rf.predict(X_test)

# Save the best model (Random Forest) and scaler
joblib.dump(models[2], 'model/cancer_model_rf.pkl')  # Random Forest
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(feature_cols, 'model/feature_cols.pkl') 

 # Save column names
print("\nModel, scaler, and feature names saved!")
print("\nRandom Forest predictions (first 20):")
print(rf_pred[:20])
print("Actual labels (first 20):")
print(y_test[:20])