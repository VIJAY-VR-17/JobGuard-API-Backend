# app.py
import joblib
import pandas as pd
import os
from flask import Flask, request, jsonify
from flask_cors import CORS 

# --- Initialization ---
app = Flask(__name__)
CORS(app) # Enable CORS so the browser extension can call this API

MODEL_PATH = 'jobguard_model_v1.pkl'

# Load the trained model pipeline globally when the server starts
try:
    model_pipeline = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}. Check if the file is present.")
    model_pipeline = None

# --- API Endpoint: /predict ---
@app.route('/predict', methods=['POST'])
def predict():
    if model_pipeline is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        # 1. Get the JSON data from the browser extension
        data = request.json

        # 2. Convert data to a DataFrame (Columns MUST match the training features!)
        df = pd.DataFrame({
            'all_text': [data.get('all_text', '')],
            'has_company_logo': [data.get('has_company_logo', 0)],
            'has_questions': [data.get('has_questions', 0)]
        })

        # 3. Make the prediction (0 or 1) and get probabilities
        prediction = model_pipeline.predict(df)[0]
        probabilities = model_pipeline.predict_proba(df)[0]

        # Get the confidence score for the predicted class
        confidence = probabilities[prediction]
        
        # 4. Return the result as JSON
        return jsonify({
            'prediction': int(prediction), # 0=Safe, 1=Fake
            'confidence_score': float(confidence)
        })

    except Exception as e:
        return jsonify({'error': f"Processing error: {str(e)}"}), 400

# --- Run the application ---
if __name__ == '__main__':
    # Use 0.0.0.0 and dynamic PORT for cloud deployment compatibility
    app.run(host='0.0.0.0', port=os.environ.get('PORT', 5000))