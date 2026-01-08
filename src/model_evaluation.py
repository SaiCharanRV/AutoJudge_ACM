import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_absolute_error, mean_squared_error
from preprocessing import preprocess_dataset
from feature_extraction import get_extra_features

def evaluate_models():
    print("Loading data for evaluation...")
    try:
        df = pd.read_json("data/raw/problems_data.jsonl", lines=True) 
        
        # Preprocessing
        df = preprocess_dataset(df)

        # Feature Extraction (Re-fit for standalone evaluation context)
        # Note: In a production pipeline, we should load the saved vectorizer, 
        # but for fresh evaluation of the methodology, we replicate the pipeline.
        tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 3), stop_words='english')
        X_tfidf = tfidf.fit_transform(df['text']).toarray()
        X_manual = np.array([get_extra_features(t) for t in df['text']])
        X_final = np.hstack([X_tfidf, X_manual])

        # Split for validation
        X_train, X_test, y_class_train, y_class_test, y_score_train, y_score_test = train_test_split(
            X_final, df['problem_class'], df['problem_score'], test_size=0.2, random_state=42
        )

        print("Training models (Evaluation Mode)...")
        clf = ExtraTreesClassifier(n_estimators=300, class_weight='balanced_subsample', n_jobs=-1, random_state=42)
        reg = ExtraTreesRegressor(n_estimators=300, n_jobs=-1, random_state=42)
        
        clf.fit(X_train, y_class_train)
        reg.fit(X_train, y_score_train)

        # Classification Metrics
        y_pred_class = clf.predict(X_test)
        acc = accuracy_score(y_class_test, y_pred_class)
        cm = confusion_matrix(y_class_test, y_pred_class)
        
        print(f"\n=== Classification Results ===")
        print(f"Accuracy: {acc * 100:.2f}%")
        print("\nConfusion Matrix:")
        print(cm)
        print("\nClassification Report:")
        print(classification_report(y_class_test, y_pred_class))

        # Regression Metrics
        y_pred_score = reg.predict(X_test)
        mae = mean_absolute_error(y_score_test, y_pred_score)
        rmse = np.sqrt(mean_squared_error(y_score_test, y_pred_score))

        print(f"\n=== Regression Results ===")
        print(f"Mean Absolute Error (MAE): {mae:.4f}")
        print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        
        # Save to JSON
        metrics = {
            "accuracy": acc,
            "confusion_matrix": cm.tolist(),
            "mae": mae,
            "rmse": rmse,
            "classification_report": classification_report(y_class_test, y_pred_class, output_dict=True)
        }
        with open("metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)
        print("Metrics saved to metrics.json")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    evaluate_models()
