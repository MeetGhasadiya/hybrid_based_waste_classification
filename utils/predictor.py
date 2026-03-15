import joblib
import numpy as np
import os

# Load SVM model using absolute path
model_dir = os.path.join(os.path.dirname(__file__), "..", "model")
model_path = os.path.join(model_dir, "SVM_best_model.pkl")
svm_model = joblib.load(model_path)

class_names = [
    "battery",
    "biological",
    "cardboard",
    "clothes",
    "glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash"
]

def predict(features):
    features = np.array(features).reshape(1, -1)
    # Get decision function scores and convert to probabilities using softmax
    scores = svm_model.decision_function(features)[0]
    # Apply softmax to convert scores to probabilities
    exp_scores = np.exp(scores - np.max(scores))  # Subtract max for numerical stability
    probs = exp_scores / np.sum(exp_scores)
    return probs
