import pandas as pd
import os

os.makedirs("output", exist_ok=True)

# Load data
df = pd.read_csv("data/prices.csv")

# Basic cleaning
df = df.dropna(subset=["price", "shipping_limit_date"])

# Convert to datetime
df["shipping_limit_date"] = pd.to_datetime(df["shipping_limit_date"])

# Keep only useful columns
df = df[["product_id", "shipping_limit_date", "price"]]

# Save cleaned data
df.to_csv("output/cleaned_prices.csv", index=False)

print("Data cleaning completed")
