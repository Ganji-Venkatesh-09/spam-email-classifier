import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords if not already present
try:
    stopwords.words('english')
except:
    nltk.download('stopwords')

def clean_text(text: str) -> str:
    """
    Clean a single text message:
    - Convert to lowercase
    - Remove punctuation and special characters
    - Remove extra whitespace
    - Optionally remove stopwords and apply stemming
    """
    # Lowercase
    text = text.lower()
    # Remove punctuation and digits (keep only letters and spaces)
    text = re.sub(r'[^a-z\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stopwords (optional)
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    
    # Stemming (optional)
    stemmer = PorterStemmer()
    words = [stemmer.stem(w) for w in words]
    
    return ' '.join(words)