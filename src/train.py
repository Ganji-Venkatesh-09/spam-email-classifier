import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocess import clean_text
from src.features import create_tfidf_vectorizer, fit_vectorizer, transform_texts, save_vectorizer
from src.utils import plot_confusion_matrix

def load_data(filepath='data/raw/spam.csv'):
    """
    Load the SMS Spam Collection dataset (tab‑separated, no header).
    """
    df = pd.read_csv(
        filepath,
        encoding='latin-1',
        header=None,
        delimiter='\t',
        names=['label', 'message']
    )
    # Convert labels: 'spam' -> 1, 'ham' -> 0
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    print(f"Loaded {len(df)} rows from {filepath}")
    return df

def main():
    # 1. Load data
    df = load_data()
    print(f"Data shape: {df.shape}")
    print(df['label'].value_counts())

    # 2. Preprocess messages
    print("Cleaning messages...")
    df['clean_message'] = df['message'].apply(clean_text)

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_message'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )

    # 4. Vectorize
    print("Vectorizing with TF-IDF...")
    vectorizer = create_tfidf_vectorizer(max_features=5000)
    X_train_vec = fit_vectorizer(X_train, vectorizer)
    X_test_vec = transform_texts(X_test, vectorizer)

    # 5. Train models
    print("Training MultinomialNB...")
    model_nb = MultinomialNB()
    model_nb.fit(X_train_vec, y_train)

    print("Training LogisticRegression...")
    model_lr = LogisticRegression(max_iter=1000)
    model_lr.fit(X_train_vec, y_train)

    # 6. Evaluate
    best_model = None
    best_acc = 0
    for name, model in [('Naive Bayes', model_nb), ('Logistic Regression', model_lr)]:
        y_pred = model.predict(X_test_vec)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{name} Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
        plot_confusion_matrix(y_test, y_pred, classes=['ham', 'spam'], title=f'{name} Confusion Matrix')
        
        if acc > best_acc:
            best_acc = acc
            best_model = model

    # 7. Save the best model and vectorizer
    print("\nSaving best model and vectorizer...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/spam_model.pkl')
    save_vectorizer(vectorizer, 'models/tfidf_vectorizer.pkl')
    print("Model and vectorizer saved to 'models/'")

if __name__ == "__main__":
    main()