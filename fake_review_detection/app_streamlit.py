import streamlit as st
import requests
import os
from PIL import Image

st.set_page_config(page_title="Fake Review Detection", layout="wide")

st.title("🛡️ Fake Review Detection Pipeline")
st.markdown("This uses an ensemble of 10 Machine Learning models running concurrently via a Flask Backend.")

# Layout for inputs
with st.form("prediction_form"):
    st.subheader("Submit a Review")
    
    col1, col2 = st.columns(2)
    with col1:
        user_id = st.text_input("User ID", value="user_123")
        product_id = st.text_input("Product ID (ASIN)", value="B001xyz")
    with col2:
        rating = st.slider("Rating", min_value=1, max_value=5, value=1)
        
        # Discover models
        model_names = ["All Models (Ensemble)"]
        if os.path.exists("trained_models"):
            for f in os.listdir("trained_models"):
                if f.endswith('.pkl'):
                    model_names.append(f.replace('.pkl', '').replace('_', ' '))
                    
        selected_model = st.selectbox("Model Selection", model_names)
        
    review_text = st.text_area("Review Text", "This product is a complete scam. I hate it. It broke in 2 seconds.")
    
    submitted = st.form_submit_button("Detect Fake Review")

if submitted:
    payload = {
        "text": review_text,
        "user_id": user_id,
        "product_id": product_id,
        "rating": rating,
        "timestamp": 1600000000,
        "selected_model": selected_model
    }
    
    with st.spinner(f"Analyzing review with {selected_model}..."):
        try:
            response = requests.post("http://localhost:5000/predict", json=payload)
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get("status") == "success":
                    st.success(data["summary"])
                    
                    st.progress(int(data["fake_percentage"]))
                    st.markdown(f"**Fake Review Likelihood:** {data['fake_percentage']:.1f}%")
                    
                    st.subheader("Detailed Model Breakdown")
                    preds = data["predictions"]
                    
                    cols = st.columns(5)
                    for i, (model_name, prediction) in enumerate(preds.items()):
                        with cols[i % 5]:
                            color = "red" if prediction == "Fake" else "green"
                            st.markdown(f"**{model_name}**:<br><span style='color:{color}'>{prediction}</span>", unsafe_allow_html=True)
                else:
                    st.error("Error from API: " + str(data))
            else:
                st.error("Failed to reach API. Make sure app_flask.py is running.")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")

st.divider()

st.subheader("Model Confusion Matrices")
st.markdown("Below are the confusion graphs detailing the performance of the 10 models on the validation set.")

cm_dir = "trained_models"
if os.path.exists(cm_dir):
    cm_images = [f for f in os.listdir(cm_dir) if f.startswith("cm_") and f.endswith(".png")]
    
    if cm_images:
        cm_cols = st.columns(5)
        for i, img_name in enumerate(cm_images):
            try:
                img = Image.open(os.path.join(cm_dir, img_name))
                model_title = img_name.replace("cm_", "").replace(".png", "").replace("_", " ")
                
                with cm_cols[i % 5]:
                    st.image(img, caption=model_title, use_container_width=True)
            except Exception as e:
                pass
    else:
        st.info("No confusion matrices found yet. Train the models first!")
else:
    st.info("trained_models folder not found. Train the models first!")
