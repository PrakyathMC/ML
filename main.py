# =============================================================================
# 🎯 PROJECT: Breast Cancer Prediction using Machine Learning
# 📊 Dataset: Wisconsin Breast Cancer Dataset (built into sklearn)
# 🤖 Model: Logistic Regression
# 🏷️ Level: Beginner
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# =============================================================================
# SECTION 1 — LOAD THE DATA
# What we're doing: Loading the breast cancer dataset directly from sklearn.
# It contains 569 samples with 30 features (cell measurements from biopsies).
# Target: 0 = Malignant (cancerous), 1 = Benign (not cancerous)
# =============================================================================


data = load_breast_cancer()
 
# Convert to a pandas DataFrame for easier exploration
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target  # 0 = Malignant, 1 = Benign
 
print("=" * 60)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 60)
print(f"Total Samples   : {df.shape[0]}")
print(f"Total Features  : {df.shape[1] - 1}")  # Exclude target column
print(f"Classes         : Malignant (0) | Benign (1)")
print("=" * 60)


# SECTION 2 — EXPLORE THE DATA (EDA)
# What we're doing: Looking at the first few rows and class distribution.
# This tells us what the data looks like and if it's balanced.
# =============================================================================
 
print("\n📋 FIRST 5 ROWS OF THE DATASET:")
print("-" * 60)
print(df[['mean radius', 'mean texture', 'mean area', 'mean smoothness', 'target']].head())
 
print("\n📊 CLASS DISTRIBUTION:")
print("-" * 60)
class_counts = df['target'].value_counts()
print(f"Malignant (0) : {class_counts[0]} samples")
print(f"Benign    (1) : {class_counts[1]} samples")
print("-" * 60)


# SECTION 3 — VISUALIZATIONS
# What we're doing: Two plots —
#   1. Class distribution bar chart (how many malignant vs benign)
#   2. Correlation heatmap (which features are related to each other)
# =============================================================================
 
# # --- Plot 1: Class Distribution ---
# plt.figure(figsize=(6, 4))
# sns.countplot(x='target', data=df, palette=['#e74c3c', '#2ecc71'])
# plt.title('Cancer Diagnosis Distribution', fontsize=14, fontweight='bold')
# plt.xticks([0, 1], ['Malignant', 'Benign'], fontsize=12)
# plt.xlabel('Diagnosis', fontsize=12)
# plt.ylabel('Count', fontsize=12)
# plt.tight_layout()
# plt.savefig('class_distribution.png', dpi=150)
# plt.show()
# print("✅ Plot saved: class_distribution.png")


# # --- Plot 2: Correlation Heatmap (top 10 features only for clarity) ---
# top_features = ['mean radius', 'mean texture', 'mean perimeter',
#                 'mean area', 'mean smoothness', 'mean compactness',
#                 'mean concavity', 'mean symmetry', 'mean fractal dimension', 'target']
 
# plt.figure(figsize=(10, 8))
# sns.heatmap(df[top_features].corr(), annot=True, fmt='.2f',
#             cmap='coolwarm', linewidths=0.5, annot_kws={"size": 8})
# plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
# plt.tight_layout()
# plt.savefig('correlation_heatmap.png', dpi=150)
# plt.show()
# print("✅ Plot saved: correlation_heatmap.png")

# SECTION 4 — FEATURE SELECTION
# What we're doing: Using all 30 features for this beginner model.
# We separate features (X) from the label (y = what we want to predict).
# Then we scale the features — important for Logistic Regression to work well.
# =============================================================================
 
X = df.drop('target', axis=1)   # All 30 features
y = df['target']                 # What we're predicting (0 or 1)
 
# Scale features: makes all values comparable (same range)
# Logistic Regression performs better when features are on the same scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
 
print("\n✅ FEATURE SELECTION COMPLETE")
print(f"Features used  : {X.shape[1]}")
print(f"Feature scaling: StandardScaler applied")

# SECTION 5 — TRAIN / TEST SPLIT
# What we're doing: Splitting data into training (80%) and testing (20%).
# The model learns from training data. We test it on data it has never seen.
# This is how we measure if it actually learned something real.
# =============================================================================
 
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
 
print("\n✅ TRAIN / TEST SPLIT COMPLETE")
print("=" * 60)
print(f"Training Samples : {X_train.shape[0]} (80%)")
print(f"Testing Samples  : {X_test.shape[0]}  (20%)")
print("=" * 60)


# SECTION 6 — TRAIN THE MODEL
# What we're doing: Training a Logistic Regression model.
# Despite the name, Logistic Regression is used for classification (0 or 1).
# It learns the relationship between the 30 features and the diagnosis.
# =============================================================================
 
model = LogisticRegression(max_iter=10000, random_state=42)
model.fit(X_train, y_train)
 
print("\n✅ MODEL TRAINED SUCCESSFULLY")
print("Algorithm used  : Logistic Regression")


# SECTION 7 — RESULTS & OUTPUT
# What we're doing: Testing the model on unseen data and measuring performance.
# Accuracy = how many predictions were correct overall
# Confusion Matrix = breakdown of correct vs incorrect predictions
# =============================================================================
 
y_pred = model.predict(X_test)
 
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
 
print("\n" + "=" * 60)
print("📊 MODEL RESULTS")
print("=" * 60)
print(f"✅ Accuracy       : {accuracy * 100:.2f}%")
print("=" * 60)
print("\n📋 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))



# 📸 SCREENSHOT 7 — Terminal output above (Accuracy + Classification Report)
# Why: The money shot — showing ~95%+ accuracy is your proof of concept
# This is the climax of your reel. "95% accurate. Built in Python. In minutes."
# =============================================================================
 
# --- Confusion Matrix Plot ---
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Malignant', 'Benign'],
            yticklabels=['Malignant', 'Benign'],
            annot_kws={"size": 14})
plt.title('Confusion Matrix — Cancer Prediction', fontsize=13, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("✅ Plot saved: confusion_matrix.png")
 
# =============================================================================
# 📸 SCREENSHOT 8 — confusion_matrix.png
# Why: Visually shows how many cancers the model got right/wrong
# Clean blue heatmap — looks great and tells the full story at a glance
# =============================================================================
 
# =============================================================================
# SECTION 8 — SAMPLE PREDICTION
# What we're doing: Running the model on a single new patient's data.
# This makes it real — "give it numbers, it tells you if it's cancer."
# =============================================================================
 
# Taking one real sample from the test set to demonstrate
sample = X_test[0].reshape(1, -1)
prediction = model.predict(sample)
actual = y_test.iloc[0]
 
print("\n" + "=" * 60)
print("🔬 SAMPLE PREDICTION")
print("=" * 60)
print(f"Model Predicted : {'Benign ✅' if prediction[0] == 1 else 'Malignant ⚠️'}")
print(f"Actual Diagnosis: {'Benign ✅' if actual == 1 else 'Malignant ⚠️'}")
print("=" * 60)
print("\n✅ Project Complete. Model ready.")