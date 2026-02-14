import gradio as gr
import joblib
import pickle
import os
import numpy as np
import pandas as pd
import shap
import json
import matplotlib.pyplot as plt
import xgboost as xgb
from src.preprocessing import preprocess_text
from datetime import datetime

# --- CONFIGURATION ---
MODELS_DIR = "models/"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "best_voting_ensemble.pkl")
XGB_MODEL_PATH = os.path.join(MODELS_DIR, "best_xgboost.pkl")
FEEDBACK_FILE = "feedback.csv"

# --- LOAD RESOURCES ---
print("⏳ Loading resources...")
try:
    with open(VECTORIZER_PATH, "rb") as f:
        tfidf_vectorizer = pickle.load(f)
    print("✅ Vectorizer loaded.")
    
    model = joblib.load(MODEL_PATH)
    print(f"✅ Main Model loaded: {type(model).__name__}")
    
    # Load XGBoost specifically for SHAP
    if os.path.exists(XGB_MODEL_PATH):
        try:
            # 1. Nạp Booster gốc
            xgb_model = joblib.load(XGB_MODEL_PATH)
            booster = xgb_model.get_booster()
            
            # 2. Ép base_score về giá trị float duy nhất để tránh lỗi SHAP Multiclass
            # Chúng ta dùng save_config và load_config để "ghi đè" cấu hình
            config = json.loads(booster.save_config())
            if 'learner' in config and 'learner_model_param' in config['learner']:
                config['learner']['learner_model_param']['base_score'] = "0.5"
                booster.load_config(json.dumps(config))
            
            # 3. Khởi tạo Explainer với model_output="raw" 
            # (raw luôn là phương án an toàn nhất cho mô hình cây đa lớp)
            explainer = shap.TreeExplainer(booster, model_output="raw")
            print("✅ SHAP Explainer initialized successfully.")
            
        except Exception as e:
            print(f"⚠️ SHAP Initialization Failed: {e}")
            explainer = None
    else:
        explainer = None
        print("⚠️ XGBoost model not found. SHAP disabled.")

except Exception as e:
    print(f"❌ Error loading resources: {e}")
    raise e

# --- FEEDBACK LOGGING ---
if not os.path.exists(FEEDBACK_FILE):
    pd.DataFrame(columns=["Timestamp", "Text", "Predicted_Label", "User_Feedback"]).to_csv(FEEDBACK_FILE, index=False)

def log_feedback(text, predicted_label, feedback_type):
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = pd.DataFrame([{
            "Timestamp": timestamp,
            "Text": text,
            "Predicted_Label": predicted_label,
            "User_Feedback": feedback_type
        }])
        record.to_csv(FEEDBACK_FILE, mode='a', header=False, index=False)
        return "Cảm ơn bạn đã góp ý! (Feedback saved)"
    except Exception as e:
        return f"Lỗi lưu feedback: {e}"

# --- PREDICTION FUNCTION ---
def predict_sentiment(text):
    if not text or not text.strip():
        return None, None, "⚠️ Vui lòng nhập nội dung."

    # 1. Preprocess
    processed_text = preprocess_text(text)
    
    # 2. Vectorize
    vectorized_text = tfidf_vectorizer.transform([processed_text])
    
    # 3. Predict Probability
    try:
        proba = model.predict_proba(vectorized_text)[0]
        labels = ["Tiêu cực (NEG) 😡", "Trung lập (NEU) 😐", "Tích cực (POS) 😍"]
        confidences = {labels[i]: float(proba[i]) for i in range(len(labels))}
        
        top_label_idx = np.argmax(proba)
        top_label = labels[top_label_idx]
        
        return confidences, top_label, "Hoàn tất."
        
    except Exception as e:
        return None, None, f"Error: {str(e)}"

# --- SHAP EXPLANATION FUNCTION ---
def explain_sentiment(text):
    if not explainer:
        return None
        
    if not text or not text.strip():
        return None
        
    # 1. Preprocess
    processed_text = preprocess_text(text)
    
    # 2. Vectorize
    vectorized_text = tfidf_vectorizer.transform([processed_text])
    
    # 3. Predict & Explain
    shap_values = explainer.shap_values(vectorized_text)
    
    # Get top predicted class by XGBoost (might differ slightly from Ensemble)
    xgb_pred_idx = int(xgb_model.predict(vectorized_text)[0])
    
    # Handle SHAP output format (List vs Array)
    if isinstance(shap_values, list):
         values_to_plot = shap_values[xgb_pred_idx]
         base_vals = explainer.expected_value[xgb_pred_idx]
    else:
         if len(shap_values.shape) == 3:
              values_to_plot = shap_values[:, :, xgb_pred_idx]
              base_vals = explainer.expected_value[xgb_pred_idx] if isinstance(explainer.expected_value, list) else explainer.expected_value
         else:
              values_to_plot = shap_values
              base_vals = explainer.expected_value

    # Create Waterfall plot
    explanation = shap.Explanation(values_to_plot[0], 
                                   base_values=base_vals,
                                   data=vectorized_text.toarray()[0], 
                                   feature_names=tfidf_vectorizer.get_feature_names_out())
    
    # Render with Matplotlib
    plt.figure(figsize=(10, 5))
    shap.plots.waterfall(explanation, max_display=10, show=False)
    fig = plt.gcf()
    plt.tight_layout()
    return fig

# --- GRADIO INTERFACE ---
custom_css = """
.container {max_width: 900px; margin: auto; padding-top: 20px}
footer {visibility: hidden}
"""

with gr.Blocks(css=custom_css, title="Vietnamese Sentiment Analysis Pro") as demo:
    gr.Markdown(
        """
        # 🇻🇳 Vietnamese Sentiment Analysis (Pro Version)
        ### Phân tích cảm xúc & Giải thích AI (XAI)
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="Bình luận của bạn", 
                placeholder="Nhập nội dung vào đây...",
                lines=5
            )
            with gr.Row():
                submit_btn = gr.Button("🔍 Phân tích", variant="primary")
                explain_btn = gr.Button("🧠 Giải thích (SHAP)")
            
            gr.Examples(
                examples=[
                    ["Shop phục vụ rất nhiệt tình, sẽ ủng hộ dài dài."],
                    ["Sản phẩm dùng chán quá, giao hàng thì chậm."],
                    ["Cũng bình thường, không có gì đặc sắc."],
                    ["Tuy giao hàng hơi chậm nhưng đóng gói rất kỹ."],
                    ["Hàng ok la lắm nha mng mua đi"]
                ],
                inputs=input_text
            )

        with gr.Column(scale=1):
            # Status
            status_text = gr.Markdown("Sẵn sàng...")
            
            # Outputs
            output_label = gr.Label(label="Kết quả dự đoán", num_top_classes=3)
            
            # Hidden state to store top label for feedback
            top_label_state = gr.State()
            
            # Feedback
            with gr.Row():
                like_btn = gr.Button("👍 Đúng", size="sm")
                dislike_btn = gr.Button("👎 Sai", size="sm")
            
            feedback_status = gr.Markdown("")
            
            # SHAP Plot
            shap_plot = gr.Plot(label="Tại sao AI chọn nhãn này?")

    # --- EVENT LISTENERS ---
    
    # 1. Prediction
    submit_btn.click(
        fn=predict_sentiment, 
        inputs=input_text, 
        outputs=[output_label, top_label_state, status_text]
    )
    input_text.submit(
        fn=predict_sentiment, 
        inputs=input_text, 
        outputs=[output_label, top_label_state, status_text]
    )
    
    # 2. Explanation (SHAP)
    explain_btn.click(
        fn=explain_sentiment,
        inputs=input_text,
        outputs=shap_plot
    )
    
    # 3. Feedback
    like_btn.click(
        fn=lambda t, l: log_feedback(t, l, "Correct"),
        inputs=[input_text, top_label_state],
        outputs=feedback_status
    )
    dislike_btn.click(
        fn=lambda t, l: log_feedback(t, l, "Incorrect"),
        inputs=[input_text, top_label_state],
        outputs=feedback_status
    )

if __name__ == "__main__":
    demo.launch(share=False)
