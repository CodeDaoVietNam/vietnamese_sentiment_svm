import re
from underthesea import word_tokenize

# TEENCODE DICTIONARY
# Copying the dictionary used in training/inference notebooks
teencode_dict = {
    "ok": "tốt", "ko": "không", "k": "không", "kh": "không", "khong": "không", "kg": "không", "khg": "không", "tl": "trả lời",
    "r": "rồi", "fb": "facebook", "face": "facebook", "qá": "quá", "wá": "quá", "wa": "quá",
    "add": "thêm", "ship": "giao hàng", "order": "đặt hàng", "ch": "chưa", "m": "mình", "mik": "mình",
    "b": "bạn", "ng": "người", "n": "nó", "dc": "được", "đc": "được", "dk": "được", "sp": "sản phẩm",
    "tks": "cảm ơn", "thanks": "cảm ơn", "thank": "cảm ơn", "iu": "yêu", "yeu": "yêu",
    "good": "tốt", "gud": "tốt", "nice": "tốt", "bad": "tệ", "sad": "buồn", "verry": "rất", "very": "rất",
    "beautiful": "đẹp", "tẹt vời": "tuyệt vời", "đẹppp": "đẹp"
}

def text_lowercase(text):
    return text.lower()

def remove_punctuation(text):
    # Keep Vietnamese characters, numbers, and spaces
    return re.sub(r'[^\w\s]', ' ', text)

def replace_teencode(text):
    words = text.split()
    processed_words = [teencode_dict.get(word, word) for word in words]
    return ' '.join(processed_words)

def word_segmentation(text):
    return word_tokenize(text, format="text")

def preprocess_text(text):
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Replace Teencode
    3. Remove Punctuation
    4. Word Segmentation (Underthesea)
    """
    if not isinstance(text, str) or not text:
        return ""
        
    # 1. Lowercase
    text = text_lowercase(text)
    
    # 2. Teencode (Basic)
    text = replace_teencode(text)
    
    # 3. Remove Punctuation
    text = remove_punctuation(text)
    
    # 4. Word Segmentation
    text = word_segmentation(text)
    
    return text.strip()
