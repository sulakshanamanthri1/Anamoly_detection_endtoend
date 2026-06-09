from src.anomaly_utils import (
    load_data,
    preprocess_data,
    train_and_save_model
)

df = load_data()

X_scaled, _ = preprocess_data(df)

train_and_save_model(X_scaled)

print("Isolation Forest model saved successfully!")