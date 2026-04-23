from flask import Flask, request, jsonify
import joblib
import os
import pandas as pd
import numpy as np
import logging
from feature_engineering import extract_behavioural_features, extract_text_metadata_features, fuse_features
from preprocessing import clean_dataframe_text

from sklearn.feature_extraction.text import HashingVectorizer

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# HashingVectorizer is stateless, so we just instantiate it!
vectorizer = HashingVectorizer(n_features=20000, ngram_range=(1, 2), alternate_sign=False)

def load_models():
    models = {}
    models_dir = 'trained_models'
    if not os.path.exists(models_dir):
        return models
    for file in os.listdir(models_dir):
        if file.endswith('.pkl'):
            model_name = file.replace('.pkl', '').replace('_', ' ')
            models[model_name] = joblib.load(os.path.join(models_dir, file))
    return models

# We load models at startup
MODELS = load_models()

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint that receives JSON with 'text', 'user_id', 'product_id', 'rating', 'timestamp'.
    Predicts using ALL 10 models.
    """
    if not MODELS:
        return jsonify({"error": "Models are not trained or loaded yet."}), 500

    data = request.json
    if 'text' not in data:
        return jsonify({"error": "text is required"}), 400

    # Wrap incoming data in a DataFrame
    df = pd.DataFrame([{
        'text': data['text'],
        'user_id': data.get('user_id', 'unknown_user'),
        'asin': data.get('product_id', 'unknown_product'),
        'rating': data.get('rating', 5),
        'timestamp': data.get('timestamp', 1600000000)
    }])

    # 1. Clean Text
    df = clean_dataframe_text(df, 'text')
    
    # 2. Text Metadata
    text_meta_df = extract_text_metadata_features(df, 'clean_text')
    
    # 3. TF-IDF
    tfidf_matrix = vectorizer.transform(df['clean_text'].astype(str).tolist())
    
    # 4. Behavioural
    # For a real pipeline, we'd pull historical user data. Since it's a single point, user stats will be mostly naive.
    behaviour_df = extract_behavioural_features(df, 'user_id', 'rating', 'timestamp', 'asin')
    if 'user_id' in behaviour_df.columns:
        behaviour_df = behaviour_df.drop(columns=['user_id'])
    
    # Fill remaining behavior to match 8 columns if needed
    for col in ['number_of_reviews_by_user', 'average_rating_given_by_user', 'rating_variance', 
                'number_of_products_reviewed', 'time_gap_between_reviews', 'reviews_per_day', 
                'time_gap_variance', 'max_inactive_hours']:
        if col not in behaviour_df.columns:
            behaviour_df[col] = 0.0

    # 5. Fuse Features
    X = fuse_features(behaviour_df, text_meta_df, tfidf_matrix)

    # 6. Predict across all models
    selected_model = data.get('selected_model', 'All Models (Ensemble)')
    
    predictions = {}
    fake_count = 0
    total_models = len(MODELS)

    if selected_model == 'All Models (Ensemble)' or selected_model not in MODELS:
        for name, model in MODELS.items():
            try:
                pred = int(model.predict(X)[0])
                predictions[name] = "Fake" if pred == 1 else "Genuine"
                if pred == 1:
                    fake_count += 1
            except Exception as e:
                logger.warning(f"Failed prediction for {name}: {e}")

        percentage_fake = (fake_count / total_models) * 100 if total_models > 0 else 0
        summary_text = f"{fake_count} of the {total_models} models choose Fake Review."
    else:
        # Predict with a single model
        model = MODELS[selected_model]
        try:
            pred = int(model.predict(X)[0])
            predictions[selected_model] = "Fake" if pred == 1 else "Genuine"
            percentage_fake = 100.0 if pred == 1 else 0.0
            summary_text = f"{selected_model} detected this as a {predictions[selected_model]} Review."
        except Exception as e:
            logger.warning(f"Failed prediction for {selected_model}: {e}")
            percentage_fake = 0
            summary_text = f"Prediction failed for model: {selected_model}."

    return jsonify({
        "predictions": predictions,
        "summary": summary_text,
        "fake_percentage": float(percentage_fake),
        "status": "success"
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
