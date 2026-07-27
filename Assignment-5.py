# ==========================================
# AI-ML Assignment 5
# Employee Attrition Prediction
# Task 1: Data Understanding
# ==========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Display first five records
print("=" * 60)
print("FIRST FIVE RECORDS")
print("=" * 60)
print(df.head())

# Dataset Information
print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print(df.info())

# Summary Statistics
print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
print(df.describe())

# Identify Numerical Features
numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Identify Categorical Features
categorical_features = df.select_dtypes(include=['str']).columns.tolist()

# Target Variable
target_variable = "Attrition"

print("\n" + "=" * 60)
print("NUMERICAL FEATURES")
print("=" * 60)
print(numerical_features)

print("\n" + "=" * 60)
print("CATEGORICAL FEATURES")
print("=" * 60)
print(categorical_features)

print("\n" + "=" * 60)
print("TARGET VARIABLE")
print("=" * 60)
print(target_variable)

print("\nDataset Shape:", df.shape)

# ==========================================
# Task 2 : Data Preprocessing
# ==========================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

# Remove unnecessary columns
df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"], inplace=True)

print("\nColumns after removing unnecessary features:")
print(df.columns)

# Encode categorical columns
label_encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include=['object', 'string']).columns

for column in categorical_columns:
    df[column] = label_encoder.fit_transform(df[column])

print("\nEncoded Dataset:")
print(df.head())

# Separate features and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Set Shape:", X_train.shape)
print("Testing Set Shape:", X_test.shape)

# ==========================================
# Task 3 : Model Development
# ==========================================

print("\n" + "=" * 60)
print("MODEL DEVELOPMENT")
print("=" * 60)

# Decision Tree Classifier
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# Predictions using Decision Tree
dt_predictions = dt_model.predict(X_test)

# Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# Predictions using Random Forest
rf_predictions = rf_model.predict(X_test)

print("Decision Tree Model trained successfully.")
print("Random Forest Model trained successfully.")

# ==========================================
# Task 4 : Model Evaluation
# ==========================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# Decision Tree Metrics
dt_accuracy = accuracy_score(y_test, dt_predictions)
dt_precision = precision_score(y_test, dt_predictions)
dt_recall = recall_score(y_test, dt_predictions)
dt_f1 = f1_score(y_test, dt_predictions)

print("\nDecision Tree Performance")
print("-" * 30)
print(f"Accuracy : {dt_accuracy:.4f}")
print(f"Precision: {dt_precision:.4f}")
print(f"Recall   : {dt_recall:.4f}")
print(f"F1 Score : {dt_f1:.4f}")

# Random Forest Metrics
rf_accuracy = accuracy_score(y_test, rf_predictions)
rf_precision = precision_score(y_test, rf_predictions)
rf_recall = recall_score(y_test, rf_predictions)
rf_f1 = f1_score(y_test, rf_predictions)

print("\nRandom Forest Performance")
print("-" * 30)
print(f"Accuracy : {rf_accuracy:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall   : {rf_recall:.4f}")
print(f"F1 Score : {rf_f1:.4f}")

# Confusion Matrix - Decision Tree
cm_dt = confusion_matrix(y_test, dt_predictions)

disp_dt = ConfusionMatrixDisplay(
    confusion_matrix=cm_dt,
    display_labels=["No", "Yes"]
)

disp_dt.plot()
plt.title("Decision Tree Confusion Matrix")
plt.show()

# Confusion Matrix - Random Forest
cm_rf = confusion_matrix(y_test, rf_predictions)

disp_rf = ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=["No", "Yes"]
)

disp_rf.plot()
plt.title("Random Forest Confusion Matrix")
plt.show()

# Feature Importance
feature_importance = rf_model.feature_importances_

importance_df = (
    pd.DataFrame({
        "Feature": X.columns,
        "Importance": feature_importance
    })
    .sort_values(by="Importance", ascending=False)
)

print("\nTop 10 Important Features")
print(importance_df.head(10))

plt.figure(figsize=(10, 6))
plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()