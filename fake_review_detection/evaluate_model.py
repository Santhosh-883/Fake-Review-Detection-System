import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def evaluate_model(model, X_test, y_test, model_name="Best Model"):
    """
    Evaluates the model by calculating standard classification metrics.
    """
    logger.info(f"Evaluating {model_name}...")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1 Score': f1_score(y_test, y_pred, zero_division=0)
    }
    
    # Try ROC AUC
    try:
        metrics['ROC-AUC'] = roc_auc_score(y_test, y_pred_proba)
    except Exception as e:
        logger.warning(f"Could not calculate ROC-AUC: {e}")
        metrics['ROC-AUC'] = np.nan
        
    logger.info(f"Evaluation Metrics for {model_name}:")
    for k, v in metrics.items():
        if pd.isna(v):
            logger.info(f"  {k}: N/A")
        else:
            logger.info(f"  {k}: {v * 100:.2f}%")
        
    return metrics

def plot_confusion_matrix(model, X_test, y_test, output_file="confusion_matrix.png"):
    """
    Generates and saves the confusion matrix plot.
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Genuine', 'Fake'], yticklabels=['Genuine', 'Fake'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()
    logger.info(f"Confusion matrix plot saved to {output_file}")

def calculate_user_trust_score(behaviour_df: pd.DataFrame, user_col='reviewerID') -> pd.DataFrame:
    """
    Calculates a trust score (0 to 100) for each user based on behavioural metrics.
    A lower score implies higher likelihood of being a fake reviewer.
    """
    logger.info("Computing User Trust Scores...")
    
    scores = behaviour_df.drop_duplicates(subset=[user_col]).copy()
    
    trust_scores = pd.Series(100.0, index=scores.index)
    
    if 'reviews_per_day' in scores.columns:
        # High reviews per day penalty
        penalty_rpd = np.clip(scores['reviews_per_day'] * 2, 0, 30) # Max 30 penalty
        trust_scores -= penalty_rpd
        
    if 'rating_variance' in scores.columns:
        # High rating variance penalty or 0 variance penalty
        variance = scores['rating_variance']
        # 0 variance means they always give the same rating (suspicious if > 1 review)
        penalty_var = np.where((variance < 0.1) & (scores['number_of_reviews_by_user'] > 2), 20, 0)
        trust_scores -= penalty_var
        
    if 'average_rating_given_by_user' in scores.columns:
        # Extreme average rating penalty
        avg_rtg = scores['average_rating_given_by_user']
        penalty_ext = np.where((avg_rtg >= 4.9) | (avg_rtg <= 1.1), 15, 0)
        trust_scores -= penalty_ext
        
    if 'time_gap_between_reviews' in scores.columns:
        # Very short time gap penalty
        gap = scores['time_gap_between_reviews']
        penalty_gap = np.where(gap < 0.5, 10, 0) # Less than half a day on average
        trust_scores -= penalty_gap
        
    trust_scores = np.clip(trust_scores, 0, 100)
    scores['trust_score'] = trust_scores
    
    logger.info("User Trust Scoring complete.")
    return scores[[user_col, 'trust_score']]
