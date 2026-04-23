import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
    
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)

def preprocess_text(text: str) -> str:
    """
    Cleans review text by lowercasing, removing punctuation, 
    removing stopwords, and lemmatizing.
    """
    if not isinstance(text, str):
        return ""
        
    # Lowercase conversion
    text = text.lower()
    
    # Punctuation removal
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text) # Also remove numbers for cleaner text
    
    # Tokenization and Stopword removal
    stop_words = set(stopwords.words('english'))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized = [lemmatizer.lemmatize(word) for word in tokens]
    
    return ' '.join(lemmatized)

def clean_dataframe_text(df: pd.DataFrame, text_column: str) -> pd.DataFrame:
    """
    Applies text preprocessing to a specific column in a DataFrame.
    """
    logger.info(f"Preprocessing text in column: {text_column}...")
    df[f'clean_{text_column}'] = df[text_column].apply(preprocess_text)
    logger.info("Text preprocessing completed.")
    return df
