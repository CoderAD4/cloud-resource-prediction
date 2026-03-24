import pandas as pd

# Load only first 30k rows (SAFE)
df = pd.read_csv(
    "machine_usage.csv",
    nrows=30000
)
print("\n=== HEAD ===")
print(df.head())

print("\n=== COLUMNS ===")
print(df.columns)

print("\n=== SHAPE ===")
print(df.shape)

print("\n=== DESCRIPTION ===")
print(df.describe())