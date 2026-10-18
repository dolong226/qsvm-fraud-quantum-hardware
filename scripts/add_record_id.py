import pandas as pd

# read file
df = pd.read_csv("data/mlg-ulb/creditcard.csv")

df.insert(0, "record_id", range(1, len(df) + 1))

df.to_csv("data/mlg-ulb/creditcard_with_id.csv", index=False)