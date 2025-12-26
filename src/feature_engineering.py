import pandas as pd

df = pd.read_csv("data/clean_prices.csv")

df['price_change'] = df.groupby('product_id')['price'].diff()
df['price_change_pct'] = df.groupby('product_id')['price'].pct_change()
df['rolling_std'] = (
    df.groupby('product_id')['price']
    .rolling(5)
    .std()
    .reset_index(level=0, drop=True)
)

df = df.dropna()

df.to_csv("data/features.csv", index=False)
