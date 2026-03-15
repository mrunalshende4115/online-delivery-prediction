import pandas as pd
import numpy as np
import joblib
import json
import boto3
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt

# ---------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------
bucket = "delivery-ml-project"
input_key = "processed/cleaned_data.csv"

output_feature_key = "features/final_features_lr.csv"
output_model_key = "models/lr_model.pkl"
output_metrics_key = "metrics/lr_metrics.json"

s3 = boto3.client('s3')

# ---------------------------------------------------
# 1. LOAD CLEANED DATASET FROM S3
# ---------------------------------------------------
print("Loading cleaned dataset from S3...")

obj = s3.get_object(Bucket=bucket, Key=input_key)
df = pd.read_csv(obj['Body'])

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ---------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------
print("Applying feature engineering...")

def compute_flags(hour):
    is_peak = 1 if (7 <= hour <= 9) or (18 <= hour <= 22) else 0
    is_rush = 1 if (8 <= hour <= 10) or (17 <= hour <= 19) else 0
    return is_peak, is_rush

df["is_peak_hour_calc"], df["is_rush_hour"] = zip(*df["order_hour"].apply(compute_flags))

# Weather encoding
df["weather_rainy"] = (df["weather"] == "Rainy").astype(int)
df["weather_stormy"] = (df["weather"] == "Stormy").astype(int)

# ---------------------------------------------------
# 3. SELECT FINAL FEATURES
# ---------------------------------------------------
final_cols = [
    "distance_km",
    "num_items",
    "order_value",
    "order_hour",
    "riders_available",
    "is_peak_hour_calc",
    "is_rush_hour",
    "weather_rainy",
    "weather_stormy",
    "delivery_time_minutes"   # <-- correct target column
]

final_df = df[final_cols]

# ---------------------------------------------------
# 4. SAVE FEATURE FILE LOCALLY + UPLOAD TO S3
# ---------------------------------------------------
feature_file = "final_features_lr.csv"
final_df.to_csv(feature_file, index=False)

print(f"Saved locally: {feature_file}")

s3.upload_file(feature_file, bucket, output_feature_key)
print(f"Uploaded to s3://{bucket}/{output_feature_key}")

# ---------------------------------------------------
# 5. TRAIN LINEAR REGRESSION MODEL
# ---------------------------------------------------
print("Training Linear Regression model...")

X = final_df.drop("delivery_time_minutes", axis=1)
y = final_df["delivery_time_minutes"]

model = LinearRegression()
model.fit(X, y)

preds = model.predict(X)

rmse = sqrt(mean_squared_error(y, preds))
mae = mean_absolute_error(y, preds)
r2 = r2_score(y, preds)

print("\n===== Linear Regression Performance =====")
print("RMSE:", rmse)
print("MAE:", mae)
print("R² Score:", r2)

# ---------------------------------------------------
# 6. SAVE MODEL LOCALLY + UPLOAD TO S3
# ---------------------------------------------------
model_file = "lr_model.pkl"
joblib.dump(model, model_file)

print(f"Saved model locally: {model_file}")

s3.upload_file(model_file, bucket, output_model_key)
print(f"Uploaded model to s3://{bucket}/{output_model_key}")

# ---------------------------------------------------
# 7. SAVE METRICS LOCALLY + UPLOAD TO S3
# ---------------------------------------------------
metrics = {
    "algorithm": "Linear Regression",
    "rmse": rmse,
    "mae": mae,
    "r2": r2
}

metrics_file = "lr_metrics.json"
with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=4)

print(f"Saved metrics locally: {metrics_file}")

s3.upload_file(metrics_file, bucket, output_metrics_key)
print(f"Uploaded metrics to s3://{bucket}/{output_metrics_key}")

print("\nLinear Regression pipeline completed successfully!")
