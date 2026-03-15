import json
import pandas as pd
import boto3

bucket = "delivery-ml-project"

# S3 keys
lr_key = "metrics/lr_metrics.json"
rf_key = "metrics/rf_metrics.json"
nn_key = "metrics/nn_metrics.json"

output_key = "metrics/all_metrics.csv"

s3 = boto3.client("s3")

def load_json_from_s3(key):
    obj = s3.get_object(Bucket=bucket, Key=key)
    return json.loads(obj["Body"].read().decode("utf-8"))

print("Loading metrics from S3...")

lr = load_json_from_s3(lr_key)
rf = load_json_from_s3(rf_key)
nn = load_json_from_s3(nn_key)

print("Metrics loaded successfully!")

# Convert to DataFrame
df = pd.DataFrame([
    {
        "algorithm": lr["algorithm"],
        "rmse": lr["rmse"],
        "mae": lr["mae"],
        "r2": lr["r2"]
    },
    {
        "algorithm": rf["algorithm"],
        "rmse": rf["rmse"],
        "mae": rf["mae"],
        "r2": rf["r2"]
    },
    {
        "algorithm": nn["algorithm"],
        "rmse": nn["rmse"],
        "mae": nn["mae"],
        "r2": nn["r2"]
    }
])

# Save locally
df.to_csv("all_metrics.csv", index=False)
print("Saved all_metrics.csv locally.")

# Upload to S3
s3.upload_file("all_metrics.csv", bucket, output_key)
print(f"Uploaded to s3://{bucket}/{output_key}")

print("\nAll metrics CSV created and uploaded successfully!")
