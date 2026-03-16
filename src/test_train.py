print("Starting test")
import sys
print("Python path:", sys.path)

try:
    from src.preprocess import clean_text
    print("Imported preprocess")
    from src.features import create_tfidf_vectorizer
    print("Imported features")
    print("All good")
except Exception as e:
    print("ERROR:", e)
    import traceback
    traceback.print_exc()