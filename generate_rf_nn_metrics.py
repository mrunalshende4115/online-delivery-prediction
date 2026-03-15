import pandas as pd
import numpy as np
import joblib
import json
import boto3
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------
bucket = "delivery-ml-project"

# Feature files
rf_feature_key = "features/final_features_rf.csv"
nn_feature_key = "features/final_features_nn.csv"

# Model files
rf_model_key = "models/rf_model.pkl"
nn_model_key = "models/nn_model.pkl"

# Output metric files
rf_metrics_key = "metrics/rf_metrics.json"
nn_metrics_key = "metrics/nn_metrics.json"

s3 = boto3.client("s3")

# ---------------------------------------------------
# DOWNLOAD FEATURE FILES FROM S3
# ---------------------------------------------------
print("Downloading RF and NN feature files...")

s3.download_file(bucket, rf_feature_key, "final_features_rf.csv")
s3.download_file(bucket, nn_feature_key, "final_features_nn.csv")

print("Feature files downloaded.")

# ---------------------------------------------------
# DOWNLOAD MODELS FROM S3
# ---------------------------------------------------
print("Downloading RF and NN models...")

s3.download_file(bucket, rf_model_key, "rf_model.pkl")
s3.download_file(bucket, nn_model_key, "nn_model.pkl")

print("Models downloaded.")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------
df_rf = pd.read_csv("final_features_rf.csv")
df_nn = pd.read_csv("final_features_nn.csv")

# ---------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------
rf_model = joblib.load("rf_model.pkl")
nn_model = joblib.load("nn_model.pkl")

# ---------------------------------------------------
# RANDOM FOREST METRICS
# ---------------------------------------------------
print("Calculating Random Forest metrics...")

X_rf = df_rf.drop("delivery_time_minutes", axis=1)
y_rf = df_rf["delivery_time_minutes"]

rf_preds = rf_model.predict(X_rf)

rf_rmse = sqrt(mean_squared_error(y_rf, rf_preds))
rf_mae = mean_absolute_error(y_rf, rf_preds)   # <-- FIXED
rf_r2 = r2_score(y_rf, rf_preds)

rf_metrics = {
    "algorithm": "Random Forest",
    "rmse": rf_rmse,
    "mae": rf_mae,
    "r2": rf_r2
}

with open("rf_metrics.json", "w") as f:
    json.dump(rf_metrics, f, indent=4)

s3.upload_file("rf_metrics.json", bucket, rf_metrics_key)

print(f"Uploaded rf_metrics.json to s3://{bucket}/{rf_metrics_key}")

# ---------------------------------------------------
# NEURAL NETWORK METRICS
# ---------------------------------------------------
print("Calculating Neural Network metrics...")

X_nn = df_nn.drop("delivery_time_minutes", axis=1)
y_nn = df_nn["delivery_time_minutes"]

nn_preds = nn_model.predict(X_nn).flatten()

nn_rmse = sqrt(mean_squared_error(y_nn, nn_preds))
nn_mae = mean_absolute_error(y_nn, nn_preds)
nn_r2 = r2_score(y_nn, nn_preds)

nn_metrics = {
    "algorithm": "Neural Network",
    "rmse": nn_rmse,
    "mae": nn_mae,
    "r2": nn_r2
}

with open("nn_metrics.json", "w") as f:
    json.dump(nn_metrics, f, indent=4)

s3.upload_file("nn_metrics.json", bucket, nn_metrics_key)

print(f"Uploaded nn_metrics.json to s3://{bucket}/{nn_metrics_key}")

print("\nRF + NN metrics generated and uploaded successfully!")
