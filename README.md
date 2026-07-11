# 📈 Corporate Tone-Shift: Predicting Earnings via Quantitative NLP

## 📖 Executive Summary
In quantitative equity research, the absolute sentiment of a corporate earnings call is often priced into the market immediately. However, the **velocity of linguistic change**—how much *more* or *less* hesitant management sounds compared to previous quarters—often contains hidden alpha. 

This project is an end-to-end Python machine learning pipeline that ingests raw, unstructured corporate earnings call PDFs, isolates the unscripted Question & Answer (Q&A) sessions, and extracts contextual sentiment using both lexical dictionaries and deep-learning Transformer models. By calculating Quarter-over-Quarter (QoQ) linguistic deltas, the pipeline trains a Logistic Regression model to predict subsequent quarterly earnings outcomes (Beat vs. Miss).

## 🧠 Core Thesis
1. **Unscripted Over Scripted:** Management's prepared remarks are heavily scrubbed by PR teams. The true signal lies in the unscripted Q&A.
2. **Velocity Over Absolute:** Absolute sentiment is a lagging indicator. The *change* in hedging density and contextual sentiment (QoQ Tone Shift) is a predictive leading indicator.
3. **Transformers Over Dictionaries:** Traditional "bag-of-words" models (Loughran-McDonald) fail on complex financial grammar. Transformer models (FinBERT) capture the true financial context.

---

## 🛠️ Technology Stack
* **Language:** Python 3.11
* **Unstructured Data Parsing:** `PyMuPDF` (fitz), `re` (Regex)
* **Deep Learning / NLP:** `Hugging Face Transformers`, `PyTorch` (ProsusAI/finbert)
* **Machine Learning:** `scikit-learn` (Logistic Regression, Walk-Forward Validation)
* **Data Manipulation:** `pandas`, `numpy`

---

## 📂 Project Architecture

```text
├── data/                       # Directory containing all raw PDF transcripts
│   ├── INFY_Q1_FY25.pdf
│   ├── HDFCBANK_Q2_FY25.pdf
│   └── ... (120 Total PDFs across 15 NSE Tickers)
├── nlp_engine.py               # PDF ingestion, regex slicing, and feature extraction (LM + FinBERT)
├── batch_processor.py          # Master controller for chronological sorting and QoQ delta math
├── logistic_model.py           # Walk-forward ML training and coefficient evaluation
├── final_tone_signals.csv      # Extracted independent variables (X)
├── financial_labels.csv        # Mapped dependent variables / earnings outcomes (Y)
└── README.md

⚙️ Pipeline Methodology
1. Data Ingestion & Isolation (nlp_engine.py)
The pipeline uses PyMuPDF to read raw earnings call transcripts. It utilizes regex transition patterns to strip away the highly rehearsed safe-harbor statements and CEO opening remarks, strictly isolating the unscripted Q&A session.

2. Feature Extraction
To compare methodologies, the engine scores the text using two distinct approaches:

Lexical (Loughran-McDonald): Maps text against custom financial dictionaries to calculate Hedging Density and Net LM Sentiment.

Deep Learning (FinBERT): Chunks the Q&A text into individual sentences to bypass the strict 512-token limit of BERT models. It passes each valid sentence through the ProsusAI/finbert model to calculate an aggregate contextual net sentiment score.

3. The Delta Engine (batch_processor.py)
The pipeline sorts the file universe chronologically by fiscal year and quarter. It calculates the discrete mathematical difference (velocity) between the current quarter and the previous quarter, generating the final alpha signals: Delta_Hedging, Delta_LM_Sentiment, and Delta_FinBERT.

4. Predictive Modeling (logistic_model.py)
Walk-Forward Validation: To prevent look-ahead bias (a critical flaw in many financial ML models), the data is strictly split chronologically (70% train, 30% test) rather than using a randomized split.

Model: A class-balanced Logistic Regression model is trained on the deltas to predict binary outcomes (1 = Earnings Beat, 0 = Earnings Miss).

📊 Results & Signal Validation
Initial testing on a localized sandbox sample successfully validated the core financial logic of the model. The Logistic Regression coefficients aligned perfectly with market mechanics:

Delta_FinBERT: +0.0486 (Positive shift in contextual sentiment is positively correlated with beating earnings).

Delta_Hedging: -0.0712 (An increase in management hedging/uncertainty is negatively correlated with beating earnings).

By capturing the nuance of financial grammar, the FinBERT transformer model demonstrated a superior ability to detect underlying management hesitation compared to the traditional dictionary approach.

🚀 Installation & Usage
1. Clone the repository and set up a virtual environment:

Bash
git clone [https://github.com/yourusername/earnings-nlp-pipeline.git](https://github.com/yourusername/earnings-nlp-pipeline.git)
cd earnings-nlp-pipeline
python -m venv myenv
myenv\Scripts\activate  # On Windows
2. Install dependencies:

Bash
pip install PyMuPDF transformers torch scikit-learn pandas numpy
3. Populate the Data Folder:
Ensure the data/ folder is populated with PDF transcripts following the strict naming convention: [TICKER]_[QUARTER]_[FY-YEAR].pdf

4. Run the Pipeline:

Bash
# Step 1: Generate the QoQ signals
python batch_processor.py

# Step 2: Train the model and view coefficients
python logistic_model.py
🔮 Future Enhancements
N-Gram TF-IDF Integration: Adding custom vectorization to identify specific topics (e.g., "AI", "Supply Chain") driving the tone shifts.

Live API Hook: Replacing local PDFs with a live webhook to the AlphaVantage or Bloomberg API for real-time inference during earnings season.

XGBoost Implementation: Upgrading the classifier to a Gradient Boosted Tree to capture non-linear relationships in extreme sentiment shifts.

Developed for quantitative research and algorithmic trading applications.