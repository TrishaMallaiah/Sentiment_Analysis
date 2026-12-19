
import joblib
from preprocessing import clean_text

# Load saved model
model = joblib.load("models/sentiment_model.pkl")

# Load TF-IDF vectorizer
tfidf = joblib.load("models/tfidf_vectorizer.pkl")


def predict_sentiment(text):

    # Clean input text
    cleaned_text = clean_text(text)

    # Convert text into numerical features
    text_vector = tfidf.transform([cleaned_text])

    # Predict sentiment
    prediction = model.predict(text_vector)

    return prediction[0]


# Test the model
review = input("Enter a review or tweet: ")

result = predict_sentiment(review)

print("\nPredicted Sentiment:", result)
