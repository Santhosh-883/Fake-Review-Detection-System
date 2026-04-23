import pandas as pd
import joblib
import logging
from preprocessing import preprocess_text
from feature_engineering import extract_text_metadata_features, extract_behavioural_features, fuse_features

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FakeReviewPredictor:
    def __init__(self, model_path='best_fake_review_model.pkl', vectorizer_path='tfidf_vectorizer.pkl', user_stats_path='user_stats.csv'):
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        
        # Load precomputed user stats to append for prediction
        try:
            self.user_stats = pd.read_csv(user_stats_path)
        except Exception as e:
            logger.warning(f"Could not load precomputed user stats: {e}. Will use default zeros for behaviour.")
            self.user_stats = None

    def predict_review(self, review_text: str, user_id: str) -> dict:
        """
        Outputs fake/genuine prediction and probability score.
        """
        # 1. Prepare data
        df = pd.DataFrame({'reviewText': [review_text], 'reviewerID': [user_id]})
        
        # 2. Text preprocessing
        df['clean_reviewText'] = df['reviewText'].apply(preprocess_text)
        
        # 3. TF-IDF
        tfidf_matrix = self.vectorizer.transform(df['clean_reviewText'])
        
        # 4. Text Metadata
        text_meta_df = extract_text_metadata_features(df, 'clean_reviewText')
        
        # 5. Behavioural features
        if self.user_stats is not None and user_id in self.user_stats['user_id'].values:
            user_data = self.user_stats[self.user_stats['user_id'] == user_id].iloc[0]
            behaviour_df = pd.DataFrame([[
                user_data.get('number_of_reviews_by_user', 0),
                user_data.get('average_rating_given_by_user', 0),
                user_data.get('rating_variance', 0),
                user_data.get('number_of_products_reviewed', 0),
                user_data.get('time_gap_between_reviews', 0),
                user_data.get('reviews_per_day', 0),
                user_data.get('time_gap_variance', 0),
                user_data.get('max_inactive_hours', 0)
            ]], columns=['number_of_reviews_by_user', 'average_rating_given_by_user', 
                         'rating_variance', 'number_of_products_reviewed', 
                         'time_gap_between_reviews', 'reviews_per_day', 
                         'time_gap_variance', 'max_inactive_hours'])
        else:
            # Default empty behaviour
            behaviour_df = pd.DataFrame([[0.0]*8], columns=['number_of_reviews_by_user', 'average_rating_given_by_user', 
                                    'rating_variance', 'number_of_products_reviewed', 
                                    'time_gap_between_reviews', 'reviews_per_day', 
                                    'time_gap_variance', 'max_inactive_hours'])
            
        # 6. Fuse
        X = fuse_features(behaviour_df, text_meta_df, tfidf_matrix)
        
        # 7. Predict
        # We assume 1 is Fake and 0 is Genuine
        pred = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0] if hasattr(self.model, 'predict_proba') else None
        
        prediction_label = "Fake" if pred == 1 else "Genuine"
        
        result = {
            'prediction': prediction_label,
            'probability_genuine': f"{float(prob[0]) * 100:.2f}%" if prob is not None else "N/A",
            'probability_fake': f"{float(prob[1]) * 100:.2f}%" if prob is not None else "N/A"
        }
        
        return result

# Expose a function interface as requested
_predictor_instance = None

def predict_review(review_text: str, user_id: str) -> dict:
    global _predictor_instance
    if _predictor_instance is None:
        try:
            _predictor_instance = FakeReviewPredictor()
        except Exception as e:
            logger.error(f"Error initializing predictor: {e}")
            return {'error': str(e)}
            
    return _predictor_instance.predict_review(review_text, user_id)
