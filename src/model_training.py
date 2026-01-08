import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, classification_report
from preprocessing import preprocess_dataset
from feature_extraction import get_extra_features

def train_and_save_models():
    print("Loading data...")
    try:
        df = pd.read_json("data/raw/problems_data.jsonl", lines=True) 
        
        # Preprocessing
        df = preprocess_dataset(df)

        # Feature Engineering: TF-IDF
        print("Extracting features...")
        # Using ngrams (1,3) to capture complex phrases like "shortest path algorithm"
        tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 3), stop_words='english')
        X_tfidf = tfidf.fit_transform(df['text']).toarray()
        
        # Feature Engineering: Manual Features
        X_manual = np.array([get_extra_features(t) for t in df['text']])
        X_final = np.hstack([X_tfidf, X_manual])

        # Split for validation (80/20 split)
        X_train, X_test, y_class_train, y_class_test, y_score_train, y_score_test = train_test_split(
            X_final, df['problem_class'], df['problem_score'], test_size=0.2, random_state=42
        )

        print("Training ExtraTrees models for maximum accuracy...")
        # ExtraTrees is often superior to Random Forest for noisy text features
        clf = ExtraTreesClassifier(n_estimators=300, class_weight='balanced_subsample', n_jobs=-1, random_state=42)
        reg = ExtraTreesRegressor(n_estimators=300, n_jobs=-1, random_state=42)
        
        clf.fit(X_train, y_class_train)
        reg.fit(X_train, y_score_train)

        # Evaluation (Internal Check)
        y_pred = clf.predict(X_test)
        print(f"\nInternal Accuracy Check: {accuracy_score(y_class_test, y_pred) * 100:.2f}%")
        print(classification_report(y_class_test, y_pred))

        # Train on FULL dataset and Save
        print("Retraining on full dataset and saving models...")
        clf.fit(X_final, df['problem_class'])
        reg.fit(X_final, df['problem_score'])
        
        joblib.dump(tfidf, "data/processed/tfidf.pkl")
        joblib.dump(clf, "data/processed/classifier.pkl")
        joblib.dump(reg, "data/processed/regressor.pkl")
        print("SUCCESS: High-accuracy models saved to data/processed/!")

    except Exception as e:
        print(f"Error during training: {e}")

if __name__ == "__main__":
    train_and_save_models()
