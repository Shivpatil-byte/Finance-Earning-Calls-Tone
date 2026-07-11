import fitz  # PyMuPDF
import re
from transformers import pipeline

# ==========================================
# 1. DICTIONARIES 
# ==========================================
HEDGING_TERMS = set([
    "may", "might", "could", "perhaps", "possibly", "assume", "estimate", 
    "approximate", "subject", "uncertain", "volatile", "anticipate", 
    "believe", "expect", "guidance", "cautious", "risk"
])

LM_NEGATIVE = set([
    "decline", "decrease", "fail", "shortfall", "loss", "adverse", 
    "challenging", "difficult", "headwind", "pressure", "weaken", 
    "uncertainty", "disrupt", "slowdown", "constrained"
])

LM_POSITIVE = set([
    "achieve", "advantage", "better", "excellent", "improve", "increase", 
    "outstanding", "profit", "record", "strong", "growth", "opportunity",
    "momentum", "acceleration", "favorable"
])

# ==========================================
# 2. INITIALIZE FINBERT
# ==========================================
print("Waking up FinBERT...")
finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

# ==========================================
# 3. PDF PARSING ENGINE
# ==========================================
def extract_qa_section(pdf_path):
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"❌ Error opening {pdf_path}. Check the file name!")
        return ""
        
    full_text = ""
    for page_num in range(len(doc)):
        full_text += doc.load_page(page_num).get_text("text") + "\n"
    doc.close()

    transition_pattern = re.compile(
        r"We will now begin with the\s*question and answer session", 
        re.IGNORECASE
    )
    split_result = transition_pattern.split(full_text)

    if len(split_result) > 1:
        return split_result[1].strip()
    return full_text.strip()

# ==========================================
# 4. FEATURE EXTRACTION ENGINE
# ==========================================
def compute_lexical_features(text):
    if not text:
        return None
        
    clean_text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    words = clean_text.split()
    total_words = len(words)
    
    if total_words == 0:
        return None
        
    hedge_count = sum(1 for word in words if word in HEDGING_TERMS)
    pos_count = sum(1 for word in words if word in LM_POSITIVE)
    neg_count = sum(1 for word in words if word in LM_NEGATIVE)
    
    hedge_density = (hedge_count / total_words) * 100
    lm_sentiment = ((pos_count - neg_count) / total_words) * 100
    
    sentences = re.split(r'(?<=[.!?]) +', text.replace('\n', ' '))
    valid_sentences = [s for s in sentences if len(s.split()) > 4]
    
    bert_pos = 0
    bert_neg = 0
    
    # Process sentences in a batch to suppress heavy logging
    bert_results = finbert(valid_sentences)
    
    for res in bert_results:
        if res['label'] == 'positive':
            bert_pos += 1
        elif res['label'] == 'negative':
            bert_neg += 1
            
    total_bert = len(valid_sentences)
    net_bert_sentiment = ((bert_pos - bert_neg) / total_bert) * 100 if total_bert > 0 else 0

    return {
        "Hedging Density (%)": round(hedge_density, 3),
        "Net LM Sentiment (%)": round(lm_sentiment, 3),
        "Net FinBERT Sentiment (%)": round(net_bert_sentiment, 3)
    }

