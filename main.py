
import joblib
import os

MODEL_FILE = "sentiment_model.pkl"
VECTORIZER_FILE = "tfidf_vectorizer.pkl"


def load_model():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError("Sentiment model not found!")

    if not os.path.exists(VECTORIZER_FILE):
        raise FileNotFoundError("TF-IDF vectorizer not found!")

    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)

    return model, vectorizer


def predict_sentiment(text):
    if not isinstance(text, str):
        raise ValueError("Input must be a string.")

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    model, vectorizer = load_model()

    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)

    return prediction[0]


if __name__ == "__main__":
    print("SENTIMENT CLASSIFICATION SYSTEM")
    print("--------------------------------")

    try:
        user_text = input("Enter a sentence: ")
        result = predict_sentiment(user_text)

        print("Predicted Sentiment:", result)

    except (ValueError, FileNotFoundError) as error:
        print("Error:", error)
