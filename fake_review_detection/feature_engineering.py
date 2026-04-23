import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
from scipy.sparse import hstack, csr_matrix
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

def extract_behavioural_features(df: pd.DataFrame, user_col='reviewerID', rating_col='overall', time_col='unixReviewTime', product_col='asin') -> pd.DataFrame:
    """
    Extracts user behavioural features.
    """
    logger.info("Extracting behavioural features...")
    
    # Check if we have behavioural data
    if user_col not in df.columns or product_col not in df.columns:
        logger.warning(f"Required columns for behaviour not fully present. Returning zeros.")
        return pd.DataFrame(np.zeros((len(df), 8)), 
                            columns=['number_of_reviews_by_user', 'average_rating_given_by_user', 
                                     'rating_variance', 'number_of_products_reviewed', 
                                     'time_gap_between_reviews', 'reviews_per_day',
                                     'time_gap_variance', 'max_inactive_hours'], 
                            index=df.index)
        
    # Start user-level aggregations
    user_stats = df.groupby(user_col).agg(
        # Extract Feature 1: Total number of reviews by this specific user
        number_of_reviews_by_user=(product_col, 'count'),
        # Extract Feature 2: The average rating this user gives across all their reviews
        average_rating_given_by_user=(rating_col, 'mean' if rating_col in df.columns else lambda x: 0),
        # Extract Feature 3: Variance in ratings (does the user always give 5 stars, or is it varied?)
        rating_variance=(rating_col, 'var' if rating_col in df.columns else lambda x: 0),
        # Extract Feature 4: Number of unique products the user has reviewed
        number_of_products_reviewed=(product_col, 'nunique')
    ).reset_index()
    
    # Fill NaN variance for users with 1 review
    user_stats['rating_variance'] = user_stats['rating_variance'].fillna(0)
    
    # Time based features
    if time_col in df.columns:
        df_sorted = df.copy()
        if pd.api.types.is_numeric_dtype(df_sorted[time_col]):
            df_sorted['datetime'] = pd.to_datetime(df_sorted[time_col], unit='s')
        else:
            df_sorted['datetime'] = pd.to_datetime(df_sorted[time_col])
            
        df_sorted = df_sorted.sort_values(by=[user_col, 'datetime'])
        df_sorted['time_diff'] = df_sorted.groupby(user_col)['datetime'].diff().dt.total_seconds() / 3600.0
        
        # Extract Feature 5: Average time gap between reviews for a user in hours
        time_stats = df_sorted.groupby(user_col).agg(
            time_gap_between_reviews=('time_diff', 'mean'),
            # Extract Feature 6: Variance in the time gap (are reviews posted in sudden bursts?)
            time_gap_variance=('time_diff', 'var'),
            # Extract Feature 7: Maximum hours of inactivity for a user (longest break between reviews)
            max_inactive_hours=('time_diff', 'max')
        ).reset_index()
        time_stats['time_gap_between_reviews'] = time_stats['time_gap_between_reviews'].fillna(0)
        time_stats['time_gap_variance'] = time_stats['time_gap_variance'].fillna(0)
        time_stats['max_inactive_hours'] = time_stats['max_inactive_hours'].fillna(0)
        
        # Extract Feature 8: Average number of reviews posted per active day
        time_span = df_sorted.groupby(user_col)['datetime'].agg(lambda x: (x.max() - x.min()).days).reset_index(name='days_active')
        time_span['days_active'] = time_span['days_active'].replace(0, 1) # Avoid division by zero
        
        user_counts = df_sorted.groupby(user_col).size().reset_index(name='count')
        reviews_per_day = pd.merge(time_span, user_counts, on=user_col)
        # Formula: total reviews count divided by number of days between first and last review
        reviews_per_day['reviews_per_day'] = reviews_per_day['count'] / reviews_per_day['days_active']
        
        # Merge all
        user_stats = user_stats.merge(time_stats, on=user_col, how='left')
        user_stats = user_stats.merge(reviews_per_day[[user_col, 'reviews_per_day']], on=user_col, how='left')
    else:
        user_stats['time_gap_between_reviews'] = 0.0
        user_stats['reviews_per_day'] = 0.0
        user_stats['time_gap_variance'] = 0.0
        user_stats['max_inactive_hours'] = 0.0
    
    # Merge back to original dataframe order
    df_merged = df[[user_col]].merge(user_stats, on=user_col, how='left')
    
    features = [user_col, 'number_of_reviews_by_user', 'average_rating_given_by_user', 
                'rating_variance', 'number_of_products_reviewed', 
                'time_gap_between_reviews', 'reviews_per_day',
                'time_gap_variance', 'max_inactive_hours']
        
    return df_merged[features].fillna(0)

def extract_text_metadata_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """
    Extracts text length and sentiment score.
    """
    logger.info("Extracting text metadata features...")
    sia = SentimentIntensityAnalyzer()
    
    features = pd.DataFrame(index=df.index)
    # Extract Feature 9: Length of the text review in characters
    features['review_length'] = df[text_col].astype(str).str.len()
    
    # Calculate sentiment
    def get_sentiment(text):
        if not isinstance(text, str) or len(text.strip()) == 0:
            return 0.0
        # Extracts sentiment compound score (-1 negative, +1 positive)
        return sia.polarity_scores(text)['compound']
        
    # Extract Feature 10: Compound sentiment score of the review
    features['sentiment_score'] = df[text_col].apply(get_sentiment)
    return features

def extract_tfidf_features(df: pd.DataFrame, text_col: str, n_features: int = 20000):
    """
    Extracts features using HashingVectorizer (stateless, supports out-of-core batch learning).
    Replaces TfidfVectorizer which requires seeing the full dataset in memory.
    """
    logger.info("Extracting Hashed Text features (Batch-Safe)...")
    vectorizer = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), alternate_sign=False)
    # HashingVectorizer returns a sparse matrix natively
    tfidf_matrix = vectorizer.transform(df[text_col].astype(str).tolist())
    return tfidf_matrix, vectorizer

def fuse_features(behaviour_df: pd.DataFrame, text_meta_df: pd.DataFrame, tfidf_matrix: csr_matrix) -> csr_matrix:
    """
    Combines dense features and sparse TF-IDF matrix.
    """
    logger.info("Fusing features...")
    
    # Ensure dense dataframes are aligned and numeric
    dense_features = pd.concat([behaviour_df, text_meta_df], axis=1).astype(float)
    dense_sparse = csr_matrix(dense_features.values)
    
    # Horizontally stack
    fused_matrix = hstack([dense_sparse, tfidf_matrix])
    return fused_matrix
