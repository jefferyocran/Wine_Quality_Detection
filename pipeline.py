# data is preprocessed here
# importing necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
import joblib

import os

# Downloading the wine quality dataset
csv_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
csv_path = "winequality-red.csv"
if not os.path.exists(csv_path):
    import urllib.request
    urllib.request.urlretrieve(csv_url, csv_path)

# Loading the  Wine Quality dataset
df = pd.read_csv(csv_path, sep=';') # Note the semicolon separator

# Preprocessing & Training
X = df.drop('quality', axis=1) # the 'quality' column is dropped from dataset going into X and the quality column is assigned to y
y = df['quality']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # 80-20 train-test split

model_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

model_pipeline.fit(X_train, y_train)

# Evaluation
y_pred = model_pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Saving the trained model and pipeline
joblib.dump(model_pipeline, 'wine_quality_model.pkl')
print("Model saved as 'wine_quality_model.pkl'")