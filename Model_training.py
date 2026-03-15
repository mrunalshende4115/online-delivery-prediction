import pandas as pd
import numpy as np
import boto3
import joblib
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

# ---------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------
bucket = "delivery-ml-project"
rf_features_key = "features/final_features_rf.csv"
nn_features_key = "features/final_features_nn.csv"

rf_model_key = "models/rf_model.pkl"
nn_model_key = "models/nn_model.pkl"

s3 = boto3.client('s3')

# ---------------------------------------------------
# 1. LOAD FEATURE DATASETS FROM S3
# ---------------------------------------------------
print("Loading feature datasets from S3...")

# Random Forest dataset
obj_rf = s3.get_object(Bucket=bucket, Key=rf_features_key)
df_rf = pd.read_csv(obj_rf['Body'])

# Neural Network dataset
obj_nn = s3.get_object(Bucket=bucket, Key=nn_features_key)
df_nn = pd.read_csv(obj_nn['Body'])

print("Datasets loaded successfully!")
print("RF dataset shape:", df_rf.shape)
print("NN dataset shape:", df_nn.shape)

# ---------------------------------------------------
# 2. TRAIN-TEST SPLIT
# ---------------------------------------------------
target = "delivery_time_minutes"

X_rf = df_rf.drop(columns=[target])
y_rf = df_rf[target]

X_nn = df_nn.drop(columns=[target])
y_nn = df_nn[target]

X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(
    X_rf, y_rf, test_size=0.2, random_state=42
)

X_train_nn, X_test_nn, y_train_nn, y_test_nn = train_test_split(
    X_nn, y_nn, test_size=0.2, random_state=42
)

print("Train-test split completed.")

# ---------------------------------------------------
# 3. TRAIN RANDOM FOREST MODEL
# ---------------------------------------------------
print("\nTraining Random Forest model...")

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_rf, y_train_rf)

rf_pred = rf.predict(X_test_rf)

rf_mae = mean_absolute_error(y_test_rf, rf_pred)
rf_rmse = mean_squared_error(y_test_rf, rf_pred) ** 0.5
rf_r2 = r2_score(y_test_rf, rf_pred)

print("Random Forest Performance:")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R²:", rf_r2)

# ---------------------------------------------------
# 4. TRAIN NEURAL NETWORK MODEL
# ---------------------------------------------------
print("\nTraining Neural Network (MLP) model...")

nn = MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)

nn.fit(X_train_nn, y_train_nn)

nn_pred = nn.predict(X_test_nn)

nn_mae = mean_absolute_error(y_test_nn, nn_pred)
nn_rmse = mean_squared_error(y_test_nn, nn_pred) ** 0.5
nn_r2 = r2_score(y_test_nn, nn_pred)

print("Neural Network Performance:")
print("MAE:", nn_mae)
print("RMSE:", nn_rmse)
print("R²:", nn_r2)

# ---------------------------------------------------
# 5. SAVE MODELS LOCALLY
# ---------------------------------------------------
joblib.dump(rf, "rf_model.pkl")
joblib.dump(nn, "nn_model.pkl")

print("\nModels saved locally:")
print("- rf_model.pkl")
print("- nn_model.pkl")

# ---------------------------------------------------
# 6. UPLOAD MODELS TO S3
# ---------------------------------------------------
print("\nUploading models to S3...")

s3.upload_file("rf_model.pkl", bucket, rf_model_key)
s3.upload_file("nn_model.pkl", bucket, nn_model_key)

print("Upload completed successfully!")
print(f"Random Forest model: s3://{bucket}/{rf_model_key}")
print(f"Neural Network model: s3://{bucket}/{nn_model_key}")
