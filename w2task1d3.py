# Handling Imbalanced Data using SMOTE
# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
from collections import Counter
# Step 1: Create an imbalanced dataset
X, y = make_classification(
    n_samples=1000,
    n_features=5,
    n_informative=3,
    n_redundant=0,
    n_classes=2,
    weights=[0.90, 0.10],
    random_state=42
)
# Convert dataset into DataFrame
df = pd.DataFrame(
    X,
    columns=['Feature1', 'Feature2', 'Feature3',
             'Feature4', 'Feature5']
)
df['Target'] = y
print("Original Dataset:")
print(df.head())
# Step 2: Check class distribution
print("\nOriginal Class Distribution:")
print(Counter(y))
# Step 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# Step 4: Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Step 5: Apply SMOTE only to training data
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)
# Step 6: Check balanced class distribution
print("\nClass Distribution After SMOTE:")
print(Counter(y_train_smote))
# Step 7: Train Logistic Regression model
model = LogisticRegression(random_state=42)
model.fit(X_train_smote, y_train_smote)
# Step 8: Make predictions
y_pred = model.predict(X_test)
# Step 9: Evaluate model performance
print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Step 10: Visualize class distribution
before = Counter(y_train)
after = Counter(y_train_smote)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.bar(before.keys(), before.values())
plt.title("Before SMOTE")
plt.xlabel("Class")
plt.ylabel("Number of Samples")
plt.subplot(1, 2, 2)
plt.bar(after.keys(), after.values())
plt.title("After SMOTE")
plt.xlabel("Class")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.show()
