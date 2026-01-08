# AutoJudge: Intelligent Problem Classification System

AutoJudge is an intelligent system designed to automatically predict the difficulty class and score of programming problems based solely on their textual description. This project aims to reduce the reliance on human judgment for problem classification.

## Project Objectives
*   **Predict Problem Class**: Classify problems as `Easy`, `Medium`, or `Hard`.
*   **Predict Problem Score**: Assign a numerical difficulty score (0-10).
*   **Text-Only Approach**: Utilize only problem description, input, and output text.
*   **Web Interface**: Provide a user-friendly Streamlit web app for real-time predictions.

## Features
1.  **Data Preprocessing**: Cleans and combines problem title, description, and I/O text.
2.  **Feature Extraction**:
    *   **TF-IDF**: Extracts statistical importance of words/ngrams (up to 3-grams).
    *   **Manual Features**: Captures domain-specific keywords (e.g., "dp", "graph") and mathematical complexity.
3.  **Machine Learning Models**:
    *   **Classification**: `ExtraTreesClassifier` (Optimized for noisy text data).
    *   **Regression**: `ExtraTreesRegressor` for precise scoring.
4.  **Web UI**: A modern, responsive interface built with Streamlit.

## Installation & Usage

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Train Models**:
    ```bash
    python src/model_training.py
    ```

3.  **Run Web App**:
    ```bash
    streamlit run app.py
    ```

## Evaluation Metrics
The system is evaluated on a held-out test set (20% split).

*   **Classification Accuracy**: ~57.6%
*   **Regression MAE/RMSE**: Calculated during evaluation.

## File Structure
*   `src/preprocessing.py`: Data cleaning and text combining logic.
*   `src/feature_extraction.py`: Code for manual feature engineering.
*   `src/model_training.py`: Script to train and save models.
*   `src/model_evaluation.py`: Script to evaluate models and generate metrics.
*   `data/`: Contains raw and processed datasets.
*   `app.py`: Streamlit application entry point.
*   `processed/`: Saved model artifacts.

## Credits
Built as part of the Advanced Agentic Coding project.
