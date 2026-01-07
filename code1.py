import pandas as pd

# Load the dataset
df = pd.read_csv("email_fraud_dataset_500.csv")

# View first few rows
print(df.head())


# Check class distribution
print(df['Label'].value_counts())

