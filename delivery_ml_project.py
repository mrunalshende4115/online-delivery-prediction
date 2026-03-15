import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import boto3
from io import StringIO

# ---------------------------------------------------
# CONFIGURATION (UPDATED FOR YOUR PROJECT)
# ---------------------------------------------------
bucket = "delivery-ml-project"   # <-- your bucket name
input_key = "processed/cleaned_data.csv"  # <-- cleaned dataset from Glue
output_rf_key = "features/final_features_rf.csv"
output_nn_key = "features/final_features_nn.csv"

s3 = boto3.client('s3')

# ---------------------------------------------------
# 1. LOAD CLEANED DATASET FROM S3
# ---------------------------------------------------
print("Loading cleaned dataset from S3...")

obj = s3.get_object(Bucket=bucket, Key=input_key)
df = pd.read_csv(obj['Body'])

print("Dataset loaded successfully!")
print("Shape:", df.shape)


# ---------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------

# Peak hour flag (7–9 AM, 6–10 PM)
df['is_peak_hour'] = df['order_hour'].apply(
    lambda x: 1 if (7 <= x <= 9) or (18 <= x <= 22) else 0
)

# Rush hour flag (8–10 AM, 5–7 PM)
df['is_rush_hour'] = df['order_hour'].apply(
    lambda x: 1 if (8 <= x <= 10) or (17 <= x <= 19) else 0
)

# Distance buckets
df['distance_bucket'] = pd.cut(
    df['distance_km'],
    bins=[0, 2, 5, 8, 12],
    labels=['0-2km', '2-5km', '5-8km', '8-12km']
)

# Order size category
df['order_size_category'] = pd.cut(
    df['num_items'],
    bins=[0, 5, 12, 25],
    labels=['small', 'medium', 'large']
)

# One-hot encode categorical features
df = pd.get_dummies(
    df,
    columns=['weather', 'distance_bucket', 'order_size_category'],
    drop_first=True
)

# Interaction features
df['distance_peak_interaction'] = df['distance_km'] * df['is_peak_hour']
df['distance_rain_interaction'] = df['distance_km'] * df.get('weather_Rainy', 0)
df['items_peak_interaction'] = df['num_items'] * df['is_peak_hour']

print("Feature engineering completed.")
print("New shape:", df.shape)


# ---------------------------------------------------
# 3. SCALING FOR NEURAL NETWORK
# ---------------------------------------------------
numeric_cols = ['distance_km', 'num_items', 'order_value', 'order_hour', 'riders_available']

scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])

print("Scaling completed for Neural Network dataset.")


# ---------------------------------------------------
# 4. SAVE FINAL DATASETS LOCALLY
# ---------------------------------------------------
df.to_csv("final_features_rf.csv", index=False)
df_scaled.to_csv("final_features_nn.csv", index=False)

print("Local files saved:")
print("- final_features_rf.csv")
print("- final_features_nn.csv")


# ---------------------------------------------------
# 5. UPLOAD FINAL DATASETS BACK TO S3
# ---------------------------------------------------
print("Uploading engineered datasets to S3...")

# Upload RF dataset
s3.upload_file("final_features_rf.csv", bucket, output_rf_key)

# Upload NN dataset
s3.upload_file("final_features_nn.csv", bucket, output_nn_key)

print("Upload completed successfully!")
print("Files available in S3:")
print(f"- s3://{bucket}/{output_rf_key}")
print(f"- s3://{bucket}/{output_nn_key}")
