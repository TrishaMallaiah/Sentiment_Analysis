
from flask import Flask, render_template, request
import joblib
from src.preprocessing import clean_text

app = Flask(__name__)

model = joblib.load("models/sentiment_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    sentiment = None
    review = ""

    if request.method == "POST":
        review = request.form["review"]

        cleaned_text = clean_text(review)
        text_vector = tfidf.transform([cleaned_text])

        sentiment = model.predict(text_vector)[0]

    return render_template(
        "index.html",
        sentiment=sentiment,
        review=review
    )

if __name__ == "__main__":
    app.run(debug=True)