
import pandas as pd

# Load training dataset
data = pd.read_csv(
    "dataset/sentiment.csv",
    header=None,
    names=["Tweet_ID", "Entity", "Sentiment", "Tweet"]
)

# Keep only three sentiment categories
data = data[data["Sentiment"].isin(
    ["Positive", "Negative", "Neutral"]
)]

# Remove rows with missing tweet text
data = data.dropna(subset=["Tweet"])

# Remove empty tweet text
data["Tweet"] = data["Tweet"].str.strip()
data = data[data["Tweet"] != ""]

# Save cleaned dataset
data.to_csv("dataset/sentiment_cleaned.csv", index=False)

print("Dataset cleaning completed!")
print("\nCleaned dataset shape:", data.shape)
print("\nSentiment distribution:")
print(data["Sentiment"].value_counts())

import pandas as pd
from preprocessing import clean_text

# Load cleaned dataset
data = pd.read_csv("dataset/sentiment_cleaned.csv")

# Apply text preprocessing to every tweet
data["Cleaned_Tweet"] = data["Tweet"].apply(clean_text)

# Remove rows where cleaned text is empty
data = data[data["Cleaned_Tweet"].str.strip() != ""]

# Save preprocessed dataset
data.to_csv("dataset/sentiment_preprocessed.csv", index=False)

print("Text preprocessing completed!")
print("\nFirst 5 cleaned tweets:")
print(data[["Tweet", "Cleaned_Tweet"]].head())

print("\nFinal dataset shape:", data.shape)
