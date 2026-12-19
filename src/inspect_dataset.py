import pandas as pd

# Load the dataset
data = pd.read_csv(
    "dataset/sentiment.csv",
    header=None,
    names=["Tweet_ID", "Entity", "Sentiment", "Tweet"]
)

# Display first 5 rows
print("First 5 rows:")
print(data.head())

# Display dataset size
print("\nDataset shape:")
print(data.shape)

# Display sentiment categories
print("\nSentiment categories:")
print(data["Sentiment"].value_counts())

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())
