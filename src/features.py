from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def create_tfidf_vectorizer(max_features=5000):
    """Create a TF-IDF vectorizer with desired parameters."""
    return TfidfVectorizer(max_features=max_features, ngram_range=(1,2))

def fit_vectorizer(texts, vectorizer):
    """Fit vectorizer on texts and return transformed features."""
    return vectorizer.fit_transform(texts)

def transform_texts(texts, vectorizer):
    """Transform texts using a fitted vectorizer."""
    return vectorizer.transform(texts)

def save_vectorizer(vectorizer, path='models/tfidf_vectorizer.pkl'):
    """Save vectorizer to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(vectorizer, path)

def load_vectorizer(path='models/tfidf_vectorizer.pkl'):
    """Load vectorizer from disk."""
    return joblib.load(path)