import os
import pandas as pd
import logging
import joblib

from preprocessing import clean_dataframe_text
from feature_engineering import extract_behavioural_features, extract_text_metadata_features, extract_tfidf_features, fuse_features
from train_model import train_out_of_core

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def process_chunk(df):
    """
    Cleans, extracts features, and fuses a single chunk.
    """
    df = df.reset_index(drop=True)
    
    df = clean_dataframe_text(df, 'text')
    
    # Text Meta and Hashing Vectorizer (stateless TF-IDF equivalent)
    text_meta_df = extract_text_metadata_features(df, 'clean_text')
    tfidf_matrix, _ = extract_tfidf_features(df, 'clean_text')
    
    # Local approximation of behavioural features
    behaviour_df = extract_behavioural_features(df, 'user_id', 'rating', 'timestamp', 'asin')
    if 'user_id' in behaviour_df.columns:
        behaviour_df = behaviour_df.drop(columns=['user_id'])
        
    for col in ['number_of_reviews_by_user', 'average_rating_given_by_user', 'rating_variance', 
                'number_of_products_reviewed', 'time_gap_between_reviews', 'reviews_per_day', 
                'time_gap_variance', 'max_inactive_hours']:
        if col not in behaviour_df.columns:
            behaviour_df[col] = 0.0
            
    # Naive proxy: since Deceptive Dataset didn't have true Fake labels cleanly exported in this script 
    # we simulate fake labels for < 3 stars for the pipeline mechanics to work, 
    # OR we use the trust_score like the old main.py did.
    # We will score user trust locally to generate labels since 'is_fake' isn't explicitly natively given in Amazon jsonl
    trust_scores = pd.Series(100.0, index=df.index)
    penalty = (behaviour_df['reviews_per_day'] * 2).clip(0, 30) + np.where(behaviour_df['rating_variance'] < 0.1, 20, 0)
    trust_scores = (trust_scores - penalty).clip(0, 100)
    
    # If the df already came with 'is_fake' (like our curated deceptive dataset), keep it. Otherwise compute.
    if 'is_fake' in df.columns:
        y = df['is_fake'].values
    else:
        y = (trust_scores < 70).astype(int).values
        
    X = fuse_features(behaviour_df, text_meta_df, tfidf_matrix)

    return X, y

import numpy as np

def run_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    amazon_file = os.path.abspath(os.path.join(base_dir, "..", "datasets", "Electronics.jsonl.gz"))
    deceptive_file = os.path.abspath(os.path.join(base_dir, "..", "datasets", "deceptive-opinion.csv"))

    if not os.path.exists(amazon_file):
        logger.error(f"Amazon dataset missing at {amazon_file}. Need data to train!")
        return
        
    logger.info("Initializing Out-of-Core memory safe pipeline...")
    
    # 1. Grab first 20,000 rows independently as Validation Holdout
    logger.info("Extracting pure Validation Holdout chunk...")
    val_df = pd.read_json(amazon_file, lines=True, compression="gzip", nrows=20000)
    validation_X, validation_y = process_chunk(val_df)
    
    # Pre-process Deceptive Opinion Dataset
    deceptive_chunk = None
    if os.path.exists(deceptive_file):
        logger.info("Loading Deceptive Opinion dataset to train entirely...")
        d_df = pd.read_csv(deceptive_file)
        d_out = pd.DataFrame({
            'user_id': ['deceptive_user_' + str(i) for i in range(len(d_df))],
            'asin': ['deceptive_hotel_' + str(i % 500) for i in range(len(d_df))],
            'rating': [1 if pol == 'negative' else 5 for pol in d_df['polarity']],
            'text': d_df['text'],
            'timestamp': [1600000000] * len(d_df),
            'is_fake': [1 if src == 'deceptive' else 0 for src in d_df['deceptive']]
        })
        deceptive_chunk = process_chunk(d_out)
        
    # 2. Generator for the rest of the 200,000 training records
    def data_generator(chunksize=50000):
        if deceptive_chunk is not None:
            yield deceptive_chunk
            
        chunk_iter = pd.read_json(amazon_file, lines=True, compression="gzip", chunksize=chunksize)
        
        for i, chunk in enumerate(chunk_iter):
            if i == 0: continue # Skip first chunk (our validation set)
            
            # Stop after 4 chunks (200,000 rows)
            if i > 4: 
                logger.info("Cap of 200,000 Amazon rows reached for batch generator.")
                break
                
            X_chunk, y_chunk = process_chunk(chunk)
            yield X_chunk, y_chunk

    # 3. Train models
    train_out_of_core(data_generator(), validation_X, validation_y)

if __name__ == "__main__":
    run_pipeline()
