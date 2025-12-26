import pandas as pd
from sklearn.ensemble import IsolationForest

df = pd.read_csv("data/features.csv")

X = df[['price_change', 'price_change_pct', 'rolling_std']]

model = IsolationForest(contamination=0.03, random_state=42)
df['anomaly'] = model.fit_predict(X)

df['manipulation_flag'] = (df['anomaly'] == -1).astype(int)

df.to_csv("data/results.csv", index=False)
