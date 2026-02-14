# Vietnamese Sentiment Analysis 🇻🇳

A comprehensive Sentiment Analysis project for Vietnamese text, leveraging Machine Learning models (SVM, XGBoost, Logistic Regression) and an interactive web application with Explainable AI (SHAP).

## Key Features

*   **Advanced Preprocessing**: Handles Vietnamese specifics like **"Teen Code"** (utilizing a **Customizable Dictionary** for high flexibility with evolving slang, e.g., `hok` -> `không`), Emoji conversion, and Stopword removal.
*   **Multi-Model Architecture**: Implements and compares metrics for:
    *   Logistic Regression (Baseline)
    *   Support Vector Machines (Linear, RBF, Poly kernels)
    *   XGBoost
    *   Random Forest
    *   **Voting Ensemble** (Combining best models for optimal performance ~76% Accuracy)
*   **Interactive Web App**: Built with **Gradio**, allowing users to input text and get real-time sentiment predictions.
*   **Explainable AI**: Integrated **SHAP (SHapley Additive exPlanations)** to visualize *why* the model made a specific prediction (feature contribution analysis).
*   **User Feedback Loop**: The app collects user feedback (Correct/Incorrect) to specific files for future retraining.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/ductien/vietnamese_sentiment_svm.git
    cd vietnamese_sentiment_svm
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🖥️ Usage

### Running the Web Application
To launch the interactive interface with SHAP explanations:

```bash
python app.py
```
*   The app will open in your browser at `http://localhost:7860`.
*   Enter a Vietnamese sentence (e.g., *"Hàng chất lượng quá tệ, không bao giờ mua lại"*).
*   Click **Analyze Sentiment** to see the prediction and SHAP force plot.

### Screenshots
![App Interface](docs/images/interface.png)
*Figure 1: Interactive Gradio Interface for real-time sentiment analysis.*

![SHAP Explanation](docs/images/shap.png)
*Figure 2: SHAP Waterfall plot explaining the model's prediction logic.*

### Exploring the Notebooks
The `notebook/` directory contains the step-by-step data science workflow:
1.  `01_data_exploration.ipynb`: EDA, distribution analysis, and insights.
2.  `02_preprocessing.ipynb`: Cleaning pipeline (Tokenization, Teen code checks).
3.  `03_model_training.ipynb`: Training, Hyperparameter Tuning, and Evaluation of all models.
4.  `04_inference_demo.ipynb`: Simplified inference examples.

## Project Structure

```
vietnamese_sentiment_svm/
├── app.py                  # Main Gradio Application
├── requirements.txt        # Python dependencies
├── src/                    # Source code for preprocessing
│   ├── preprocessing.py    # Core text cleaning functions
│   ├── teencode.py         # Dictionary for teen code conversion
│   └── utils.py            # Helper utilities
├── notebook/               # Jupyter Notebooks for analysis & training
├── models/                 # Licensed/Saved models (.pkl files)
├── data/                   # Raw and Processed datasets
└── logs/                   # Application logs and feedback data
```

## Model Performance

| Model | Accuracy | F1-Score (Weighted) | Inference Time (Avg) |
| :--- | :---: | :---: | :---: |
| **Voting Ensemble** | **~76.5%** | **0.76** | **< 0.05s** |
| Logistic Regression | 74.2% | 0.74 | < 0.01s |
| SVM (Linear) | 75.1% | 0.75 | < 0.01s |
| XGBoost | 73.8% | 0.73 | ~0.02s |

*Note: Performance may vary slightly based on the random seed and data split. Inference time is estimated on a standard CPU.*

## Project Roadmap (Future Work)

To further improve the system's capabilities and deployment:

- [ ] **Model Enhancement**: Fine-tune state-of-the-art Transformer models (e.g., **PhoBERT**) for higher accuracy.
- [ ] **Deployment**: Dockerize the application and deploy to cloud platforms like **Hugging Face Spaces** or **Streamlit Cloud**.
- [ ] **Automated Updates**: Implement **Word2Vec** to automatically expand the Teen Code dictionary based on new data trends.
- [ ] **Data Pipeline**: Build a real-time data ingestion pipeline for continuous learning.

## Acknowledgements

*   **Libraries**: `scikit-learn`, `xgboost`, `gradio`, `shap`, `underthesea`, `pandas`, `numpy`.
*   **Data**: E-commerce comments dataset (Pos/Neg/Neu).

---
*Created by Nguyen Duc Tien*
