# Smart Health Hub — AI Module

Medical text classification using BioBERT.
Patient describes symptoms → model predicts medical specialty + urgency level.

## Stack
- Python 3.11
- HuggingFace Transformers (XLM-RoBERTa)
- Flask API
- scikit-learn

## API Contract
POST http://localhost:5000/predict
Request  : { "symptoms": "...", "language": "fr" }
Response : { "specialty": "Cardiologie", "confidence": 0.92, 
             "top3": [...], "urgency": "HIGH" }
