import pandas as pd
import logging
import joblib
import sys
import argparse
from feature_engineering import extract_behavioural_features, extract_text_metadata_features, fuse_features
from preprocessing import clean_dataframe_text

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_on_new_dataset(dataset_path: str, output_path: str, print_head: bool = False):
    """
    Tests the trained fake review detection model strictly on a new .jsonl.gz dataset.
    """
    logger.info(f"Loading new compressed JSON dataset from {dataset_path}...")
    
    if not dataset_path.endswith('.jsonl.gz'):
        logger.error("Error: This script only accepts compressed JSON (.jsonl.gz) files.")
        sys.exit(1)
        
    try:
        # Load compressed json data where each line is a JSON object
        df = pd.read_json(dataset_path, lines=True)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        sys.exit(1)
        
    # Auto-detect the review text column
    text_col = None
    possible_text_cols = ['reviewText', 'text', 'review_text', 'review', 'content']
    for col in possible_text_cols:
        if col in df.columns:
            text_col = col
            logger.info(f"Auto-detected text column: '{text_col}'")
            break
            
    if text_col is None:
        logger.error(f"Error: Text column not found. Available columns in your JSON: {df.columns.tolist()}")
        sys.exit(1)
        
    # Load the trained Random Forest model and TF-IDF Vectorizer
    try:
        model = joblib.load('best_fake_review_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
    except Exception as e:
        logger.error(f"Failed to load model/vectorizer. Run main.py first! Error: {e}")
        sys.exit(1)

    logger.info(f"Running batch predictions on {len(df)} reviews...")
    
    # 1. Text Preprocessing
    df = clean_dataframe_text(df, text_col)
    
    # 2. Text Metadata (Length & Sentiment)
    text_meta_df = extract_text_metadata_features(df, f'clean_{text_col}')
    
    # 3. TF-IDF Text Conversion
    tfidf_matrix = vectorizer.transform(df[f'clean_{text_col}'].astype(str).tolist())
    
    # 4. Extract Behavioural Features
    # Auto-detect necessary behavioral columns
    user_col = next((col for col in ['reviewerID', 'user_id', 'user'] if col in df.columns), None)
    product_col = next((col for col in ['asin', 'product_id', 'item_id'] if col in df.columns), None)
    rating_col = next((col for col in ['overall', 'rating', 'stars'] if col in df.columns), None)
    time_col = next((col for col in ['unixReviewTime', 'timestamp', 'time'] if col in df.columns), None)
        
    if user_col and product_col:
        logger.info(f"Behavioural columns found! Recalculating user behaviour for new dataset on-the-fly...")
        behaviour_df = extract_behavioural_features(df, user_col=user_col, rating_col=rating_col, 
                                                    time_col=time_col, product_col=product_col)
        # Drop the ID columns from feature matrix
        if user_col in behaviour_df.columns:
            behaviour_df = behaviour_df.drop(columns=[user_col])
    else:
        logger.warning("Necessary columns for user behaviour not found (need User ID and Product ID). Using default zeros for behaviour.")
        # Provide default zeros for all 8 behavioral features so the model shape matches perfectly
        behaviour_df = pd.DataFrame([[0.0]*8]*len(df), columns=[
            'number_of_reviews_by_user', 'average_rating_given_by_user', 
            'rating_variance', 'number_of_products_reviewed', 
            'time_gap_between_reviews', 'reviews_per_day',
            'time_gap_variance', 'max_inactive_hours'
        ])
        
    # 5. Fuse & Predict
    logger.info("Fusing features and generating predictions...")
    X = fuse_features(behaviour_df, text_meta_df, tfidf_matrix)
    
    preds = model.predict(X)
    probs = model.predict_proba(X) if hasattr(model, 'predict_proba') else None
    
    # Add labels back to the dataframe
    df['predicted_label'] = ['Fake' if p == 1 else 'Genuine' for p in preds]
    if probs is not None:
        df['fake_probability'] = probs[:, 1]
    
    # Drop the temporary text cleaning column completely to keep output clean
    if f'clean_{text_col}' in df.columns:
        df = df.drop(columns=[f'clean_{text_col}'])
        
    # Standardize output to always be a CSV file
    if not output_path.endswith('.csv'):
        output_path += '.csv'
        
    df.to_csv(output_path, index=False)
    
    # Calculate finding statistics
    fake_count = sum(df['predicted_label'] == 'Fake')
    genuine_count = len(df) - fake_count
    
    print("\n" + "="*50)
    print(" 🚀 TESTING COMPLETE")
    print("="*50)
    print(f" Total Reviews Processed : {len(df)}")
    print(f" 🚨 FAKE Reviews Found   : {fake_count}")
    print(f" ✅ GENUINE Reviews      : {genuine_count}")
    print(f" 💾 Results Saved To     : {output_path}")
    print("="*50 + "\n")

    if print_head:
        print("📊 Head of the outputted CSV file:")
        print(df.head())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test fake review detection purely on compressed JSON (.jsonl.gz) datasets.")
    parser.add_argument("-d", "--data", required=True, help="Filepath to your input .jsonl.gz dataset")
    parser.add_argument("-o", "--out", required=True, help="Filepath or name of the output CSV file")
    parser.add_argument("-t", "--print-head", action="store_true", help="Print the head of the outputted CSV file")
    
    args = parser.parse_args()
    
    test_on_new_dataset(args.data, args.out, args.print_head)
