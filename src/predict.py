import joblib
from src.preprocess import clean_text

def load_artifacts(model_path='models/spam_model.pkl', vectorizer_path='models/tfidf_vectorizer.pkl'):
    """Load trained model and vectorizer."""
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

def predict_message(message: str, model, vectorizer) -> str:
    """Predict if a single message is spam or ham."""
    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    return 'spam' if pred == 1 else 'ham'

def main():
    # Example usage
    model, vectorizer = load_artifacts()
    while True:
        msg = input("Enter a message (or 'quit' to exit): ")
        if msg.lower() == 'quit':
            break
        result = predict_message(msg, model, vectorizer)
        print(f"Prediction: {result}\n")

if __name__ == "__main__":
    main()