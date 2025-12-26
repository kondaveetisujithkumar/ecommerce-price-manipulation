import pandas as pd
import os
from sklearn.ensemble import IsolationForest

os.makedirs("output", exist_ok=True)

def detect_anomalies():
    df = pd.read_csv("output/cleaned_prices.csv")

    model = IsolationForest(
        n_estimators=100,
        contamination=0.02,
        random_state=42
    )

    df["anomaly"] = model.fit_predict(df[["price"]])
    df["is_manipulated"] = df["anomaly"].apply(lambda x: 1 if x == -1 else 0)

    # 🔹 METRIC (THIS IS WHAT YOU ASKED FOR)
    manipulated_ratio = df["is_manipulated"].mean() * 100
    print(f"Manipulated prices detected: {manipulated_ratio:.2f}%")

    df.to_csv("output/anomaly_prices.csv", index=False)
    print("Anomaly detection completed")

if __name__ == "__main__":
    detect_anomalies()
