import os
import glob
import pandas as pd
from nlp_engine import extract_qa_section, compute_lexical_features

# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = "data"
OUTPUT_FILE = "final_tone_signals.csv"

# ==========================================
# SORTING LOGIC FOR: TICKER_Q#_FY##.pdf
# ==========================================
def chronological_sort(filepath):
    """
    Extracts the Year and Quarter from the filename so Python 
    sorts them chronologically (e.g., FY25 before FY26, Q1 before Q2).
    """
    filename = os.path.basename(filepath).replace(".pdf", "")
    parts = filename.split("_")
    
    if len(parts) >= 3:
        quarter = parts[1]  # e.g., 'Q1'
        year = parts[2]     # e.g., 'FY26'
        return (year, quarter)
    
    return filename  # Fallback if a file is named incorrectly

def process_universe():
    all_pdfs = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    
    if not all_pdfs:
        print(f"❌ No PDFs found in '{DATA_DIR}' folder.")
        return

    tickers = set([os.path.basename(f).split('_')[0] for f in all_pdfs])
    print(f"Found {len(tickers)} companies in universe: {', '.join(tickers)}\n")
    
    master_records = []

    for ticker in tickers:
        print(f"========================================")
        print(f"🚀 PROCESSING TICKER: {ticker}")
        print(f"========================================")
        
        # Apply the custom chronological sort here
        raw_files = glob.glob(os.path.join(DATA_DIR, f"{ticker}_*.pdf"))
        ticker_files = sorted(raw_files, key=chronological_sort)
        
        previous_features = None
        
        for file_path in ticker_files:
            file_name = os.path.basename(file_path)
            print(f"  -> Analyzing: {file_name}")
            
            # 1. Extract Text
            qa_text = extract_qa_section(file_path)
            if not qa_text:
                print(f"     ⚠️ Warning: No text extracted for {file_name}")
                continue
                
            # 2. Compute Base Features
            current_features = compute_lexical_features(qa_text)
            if not current_features:
                print(f"     ⚠️ Warning: Feature computation failed for {file_name}")
                continue
            
            # 3. Calculate QoQ Deltas (if previous quarter exists)
            record = {
                "Ticker": ticker,
                "File": file_name,
                "Base_Hedging": current_features["Hedging Density (%)"],
                "Base_LM_Sentiment": current_features["Net LM Sentiment (%)"],
                "Base_FinBERT": current_features["Net FinBERT Sentiment (%)"],
                "Delta_Hedging": None,
                "Delta_LM_Sentiment": None,
                "Delta_FinBERT": None
            }
            
            if previous_features:
                record["Delta_Hedging"] = round(current_features["Hedging Density (%)"] - previous_features["Hedging Density (%)"], 3)
                record["Delta_LM_Sentiment"] = round(current_features["Net LM Sentiment (%)"] - previous_features["Net LM Sentiment (%)"], 3)
                record["Delta_FinBERT"] = round(current_features["Net FinBERT Sentiment (%)"] - previous_features["Net FinBERT Sentiment (%)"], 3)
                print(f"     ✅ Deltas calculated. FinBERT Shift: {record['Delta_FinBERT']:+.3f}%")
            else:
                print("     ℹ️ First quarter for ticker (Baseline established, no deltas).")
                
            master_records.append(record)
            previous_features = current_features

    # ==========================================
    # EXPORT TO CSV
    # ==========================================
    print("\n💾 Batch processing complete. Exporting to CSV...")
    df = pd.DataFrame(master_records)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Successfully saved {len(df)} records to {OUTPUT_FILE}")

if __name__ == "__main__":
    try:
        import pandas
    except ImportError:
        print("Pandas not found. Run: python -m pip install pandas")
        exit()
        
    process_universe()