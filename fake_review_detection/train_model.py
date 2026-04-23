import pandas as pd
import numpy as np
import logging
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from sklearn.linear_model import SGDClassifier, PassiveAggressiveClassifier, Perceptron
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from scipy.sparse import issparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def plot_and_save_cm(y_true, y_pred, model_name, output_dir):
    """
    Plots the confusion matrix and saves it.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Genuine', 'Fake'], yticklabels=['Genuine', 'Fake'])
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title(f'Confusion Matrix: {model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'cm_{model_name.replace(" ", "_")}.png'))
    plt.close()

def get_out_of_core_models():
    """
    Returns exactly 10 models that support true Out-Of-Core (Batch) Learning.
    Models were selected based on popularity in academic journals and out-of-core support.
    """
    return {
        "XGBoost Gradient Boosting (GPU)": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', tree_method='hist', device='cuda', max_depth=6),
        "XGBoost Random Forest (GPU)": xgb.XGBRFClassifier(use_label_encoder=False, eval_metric='logloss', tree_method='hist', device='cuda', max_depth=6),
        "XGBoost Deep Trees (GPU)": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', tree_method='hist', device='cuda', max_depth=9),
        "XGBoost DART (GPU)": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', tree_method='hist', device='cuda', booster='dart', max_depth=6),
        "XGBoost Fast Shallow (GPU)": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', tree_method='hist', device='cuda', max_depth=3),
        "Logistic Regression": SGDClassifier(loss='log_loss', class_weight='balanced', random_state=42),
        "Support Vector Machine (SVM)": SGDClassifier(loss='hinge', class_weight='balanced', random_state=42),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(32,), max_iter=1, learning_rate_init=0.01, random_state=42),
        "Naive Bayes": BernoulliNB(alpha=1.0),
        "Passive Aggressive Classifier": PassiveAggressiveClassifier(class_weight='balanced', random_state=42)
    }

def train_out_of_core(batch_generator, validation_X, validation_y):
    """
    Trains multiple models using partial_fit or incremental learning on endless streams of data.
    """
    models = get_out_of_core_models()
    classes = np.array([0, 1])
    
    output_dir = "trained_models"
    os.makedirs(output_dir, exist_ok=True)
    
    # State flags for XGBoost incremental booster
    xgb_first_run = True
    
    chunk_idx = 0
    for X_chunk, y_chunk in batch_generator:
        chunk_idx += 1
        logger.info(f"==== TRAINING ON BATCH {chunk_idx} [{X_chunk.shape[0]} Rows] ====")
        
        for name, model in models.items():
            try:
                if name.startswith("XGBoost"):
                    if xgb_first_run:
                        model.fit(X_chunk, y_chunk)
                    else:
                        model.fit(X_chunk, y_chunk, xgb_model=model.get_booster())
                else:
                    # Native Scikit-Learn Batch Processing
                    model.partial_fit(X_chunk, y_chunk, classes=classes)
            except Exception as e:
                logger.error(f"Error training {name} on batch {chunk_idx}: {e}")
                
        xgb_first_run = False
        
    logger.info("Out-of-Core Batch Training Complete! Evaluating...")
    best_f1, best_model, best_model_name = -1, None, ""

    for name, model in models.items():
        try:
            preds = model.predict(validation_X)
            acc = accuracy_score(validation_y, preds)
            f1 = f1_score(validation_y, preds, zero_division=0)
            
            logger.info(f"  --> {name} | Final Acc: {acc:.4f} | F1: {f1:.4f}")
            plot_and_save_cm(validation_y, preds, name, output_dir)
            
            joblib.dump(model, os.path.join(output_dir, f'{name.replace(" ", "_")}.pkl'))
            
            if f1 > best_f1:
                best_f1 = f1
                best_model = model
                best_model_name = name
                
        except Exception as e:
            logger.error(f"Validation failed for {name}: {e}")

    logger.info(f"🎉 Best Incremental Model: {best_model_name} (F1: {best_f1:.4f})")
    if best_model: joblib.dump(best_model, 'best_fake_review_model.pkl')
    return best_model, best_model_name
