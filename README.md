# Sentiment Analysis Using Machine Learning

## Project Overview
This project analyzes customer reviews and social media text using Natural Language Processing (NLP) and Machine Learning. It predicts whether the given text expresses Positive, Negative, or Neutral sentiment.

A Flask web application allows users to enter text and view the predicted sentiment.

## Objectives
- Analyze sentiment from text data.
- Clean and preprocess text using NLP techniques.
- Remove unnecessary words and symbols.
- Convert text into numerical features using TF-IDF.
- Train a machine learning classification model.
- Display sentiment predictions through a web interface.

## Technologies Used
- Python
- Pandas
- NLTK
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Flask
- HTML and CSS

## Dataset
Twitter Entity Sentiment Analysis dataset.

The dataset contains tweet text and sentiment labels. The project uses three categories:
- Positive
- Negative
- Neutral

Irrelevant records and missing tweet text were removed during preparation.

## Machine Learning Workflow
1. Load the sentiment dataset.
2. Remove irrelevant and missing records.
3. Clean text and convert it to lowercase.
4. Remove URLs, special characters, and stopwords while preserving negation words.
5. Convert text into numerical features using TF-IDF.
6. Split the dataset into training and testing sets.
7. Train a Logistic Regression model.
8. Evaluate the model using accuracy, precision, recall, and F1-score.
9. Save the trained model and vectorizer.
10. Use Flask to display sentiment predictions.

## Model Performance
- Accuracy: Approximately 79.82%
- Classification: Three-class sentiment prediction
- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF

Performance may vary for new or mixed-sentiment text.

## Project Features
- Text preprocessing and cleaning
- Positive, Negative, and Neutral sentiment classification
- Machine learning prediction for new text
- Flask-based user interface
- Color-coded sentiment results
- Saved model for reuse

## Project Structure
```text
Sentiment_Analysis/
├── dataset/
│   ├── sentiment.csv
│   ├── sentiment_cleaned.csv
│   └── sentiment_preprocessed.csv
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── src/
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── app.py
├── requirements.txt
└── README.md

```

## How to Run the Project

### 1. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Run the Flask application
```bash
python app.py
```

### 3. Open in browser
Visit:
http://127.0.0.1:5000

Enter a review or tweet and click Analyze Sentiment to view the prediction.

## Future Enhancements
- Improve prediction accuracy
- Handle sarcasm and mixed sentiment
- Add sentiment confidence scores
- Support additional languages

## Author
Trisha

## Project Type
AI / Machine Learning Internship Project
## Application Screenshot

![Sentiment Analysis Web Application](screenshots/sentiment-analysis.png)