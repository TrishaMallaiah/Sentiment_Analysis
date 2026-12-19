
import re
import nltk
from nltk.corpus import stopwords

# Download English stopwords
nltk.download("stopwords")

# Get English stopwords
stop_words = set(stopwords.words("english"))

# Preserve negative words
stop_words = stop_words - {"not", "no", "nor"}

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s']", "", text)

    # Split text into words
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Join words
    return " ".join(words)


# Test the function
sample = "This product is NOT good! I am very disappointed."

print("Original:", sample)
print("Cleaned:", clean_text(sample))
