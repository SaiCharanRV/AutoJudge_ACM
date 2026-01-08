# AutoJudge 🧠
### Automated Programming Problem Difficulty Predictor

AutoJudge is a Machine Learning–based web application that predicts the **difficulty level** of programming problems (**Easy / Medium / Hard**) and assigns a **numerical difficulty score (0–10)** based on the textual description of the problem.

The system uses **Natural Language Processing (NLP)** and **supervised learning models** to analyze programming problem statements and estimate their complexity.

---

## 🚀 Features
- Difficulty classification: **Easy / Medium / Hard**
- Numerical difficulty scoring (0–10)
- Text-based analysis using **TF-IDF (1-3 ngrams)** + **Manual Domain Features**
- Interactive **Streamlit** web interface with **Glassmorphism UI**
- End-to-end ML workflow:
  - Data preprocessing (Regex-based cleaning)
  - Feature extraction (Statistical + Rule-based)
  - Model training (Ensemble Learning)
  - Web-based inference

---

## 📊 Dataset Used

The dataset consists of thousands of competitive programming problems stored in **JSONL format**.
It was provided by **the Club** for the purpose of this project.
Each data entry includes:
- Problem title and description
- Input specification
- Output specification
- Difficulty class label (Easy / Medium / Hard)
- Numerical difficulty score (0.0 - 10.0)

**Dataset location:** `data/raw/problems_data.jsonl`

---

## 🧠 Approach and Models Used

1. **Data Preprocessing**
   - Combined title, description, input description, and output description into a single text context.
   - Applied custom Regex cleaning to **preserve mathematical symbols** (`+`, `-`, `%`, `<`, `>`) which are critical for algorithmic complexity analysis.

2. **Feature Extraction**
   - **TF-IDF Vectorization**: Extracts statistical n-grams (unigrams, bigrams, trigrams) to capture algorithmic terminology (e.g., "shortest path", "binary search").
   - **Manual Domain Features**: Extracts 9 heuristic features including:
     - Mathematical symbol density
     - Keyword counts (e.g., "dp", "graph", "simple")
     - Complexity constraint indicators ("log", "n^2")

3. **Model Experimentation & Selection**
   I have tested multiple algorithms to ensure the best performance:
   - **Linear Regression / Linear SVC**: Failed to capture non-linear relationships in text data.
   - **Support Vector Machines (SVM)**: Good, but slower and less accurate on this high-dimensional dataset.
   - **ExtraTrees (Selected)**: Achieved the **highest accuracy**. It handled the noisy text features best and prevented overfitting.

4. **Final Models Selected**
   - **Classification:** ExtraTreesClassifier (Ensemble of Randomized Trees)
   - **Regression:** ExtraTreesRegressor

   I have used the AI-tools to make the code more readable.
---

## 📈 Evaluation Metrics

The system was evaluated on a 20% held-out test set.

- **Classification Accuracy:** **57.59%**
- **Regression Metrics:**
  - **Mean Absolute Error (MAE):** 1.68
  - **Root Mean Squared Error (RMSE):** 2.05


---

## 🖥️ Web Interface Explanation

The web interface is built using **Streamlit** and features a **Multi-Step Wizard**:

1.  **Step 1: Problem Details**: User enters the Title and Description.
2.  **Step 2: I/O Context**: User enters Input and Output constraints.
3.  **Step 3: Analysis**: The system predicts the results.

**Key UI Elements:**
- **Glassmorphism Design**: Modern, translucent cards for results.
- **Dynamic Progress Bar**: Visualizes the 0-10 difficulty score.
- **Interactive Wizard**: Reduces information overload.

---

## ⚠️ Important Note About Model Files

The trained model files (`classifier.pkl` and `regressor.pkl`) are **not included** in this repository due to GitHub's **100 MB file size limit**.

**You must generate them locally** (it takes < 1 minute) or **download them from the link provided in the next step**.
---

## 🛠️ How to Run the Project

### STEP 1: Clone the repository
```bash
git clone https://github.com/SaiCharanRV/AutoJudge_ACM
cd AutoJudgeFinal
```

### STEP 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### STEP 3: Add Model Files (Critical!)
The trained model files (`classifier.pkl` and `regressor.pkl`) are excluded from GitHub due to size limits.

**You must download them and place them in `data/processed/`.**

🔗 **https://drive.google.com/drive/folders/1aKMmlSesg_Yh54r5UHZbDbZzAMhuO6h3?usp=sharing**
*(This link contains: `classifier.pkl`, `regressor.pkl`)*

**Alternative:** You can also regenerate the models locally by running:
```bash
python src/model_training.py
```

### STEP 4: Run the Web App
```bash
streamlit run app.py
```

---

## 📄 Project Report
A detailed project report explaining the problem statement, methodology, experimental results, and conclusion is available here:
🔗 **https://drive.google.com/file/d/1zq5zRxsfS-7JR5WhaIx7RtrI4W-oU6Z6/view?usp=sharing**

---

## 🎥 Demo Video
 🔗 **https://drive.google.com/file/d/1b-YlqbGVfCNur9vAWR4B0HebEl2Glxor/view?usp=sharing**

---



## My Details
 **Rachamadugu Venkata Sai Charan**,
   B.Tech Electronics and Communication Engineering,
   IIT Roorkee
