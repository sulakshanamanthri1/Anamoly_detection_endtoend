import seaborn as sns
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


def load_data():
    return sns.load_dataset("penguins")


def preprocess_data(df):

    df = df.dropna()

    features = [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g"
    ]

    X = df[features]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, df


def train_and_save_model(X_scaled):

    model = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    model.fit(X_scaled)

    joblib.dump(
        model,
        "models/isolation_forest.pkl"
    )


def load_model():

    return joblib.load(
        "models/isolation_forest.pkl"
    )


def plot_anomalies(df):

    fig, ax = plt.subplots(figsize=(8, 5))

    normal = df[df["Anomaly"] == 1]
    anomaly = df[df["Anomaly"] == -1]

    ax.scatter(
        normal["bill_length_mm"],
        normal["flipper_length_mm"],
        label="Normal"
    )

    ax.scatter(
        anomaly["bill_length_mm"],
        anomaly["flipper_length_mm"],
        label="Anomaly"
    )

    ax.set_title("Isolation Forest Anomaly Detection")
    ax.set_xlabel("Bill Length (mm)")
    ax.set_ylabel("Flipper Length (mm)")
    ax.legend()

    return fig