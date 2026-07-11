import pandas as pd

# Define the 24 files across the 3 companies and 8 quarters
data = [
    # INFY
    {"Ticker": "INFY", "File": "INFY_Q1_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "INFY", "File": "INFY_Q2_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "INFY", "File": "INFY_Q3_FY25.pdf", "Target_Beat": 0},
    {"Ticker": "INFY", "File": "INFY_Q4_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "INFY", "File": "INFY_Q1_FY26.pdf", "Target_Beat": 1},
    {"Ticker": "INFY", "File": "INFY_Q2_FY26.pdf", "Target_Beat": 0},
    {"Ticker": "INFY", "File": "INFY_Q3_FY26.pdf", "Target_Beat": 1},
    {"Ticker": "INFY", "File": "INFY_Q4_FY26.pdf", "Target_Beat": 1},
    
    # M&M
    {"Ticker": "M&M", "File": "M&M_Q1_FY25.pdf", "Target_Beat": 0},
    {"Ticker": "M&M", "File": "M&M_Q2_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "M&M", "File": "M&M_Q3_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "M&M", "File": "M&M_Q4_FY25.pdf", "Target_Beat": 0},
    {"Ticker": "M&M", "File": "M&M_Q1_FY26.pdf", "Target_Beat": 1},
    {"Ticker": "M&M", "File": "M&M_Q2_FY26.pdf", "Target_Beat": 1},
    {"Ticker": "M&M", "File": "M&M_Q3_FY26.pdf", "Target_Beat": 0},
    {"Ticker": "M&M", "File": "M&M_Q4_FY26.pdf", "Target_Beat": 1},
    
    # HDFCBANK
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q1_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q2_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q3_FY25.pdf", "Target_Beat": 1},
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q4_FY25.pdf", "Target_Beat": 0},
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q1_FY26.pdf", "Target_Beat": 1},
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q2_FY26.pdf", "Target_Beat": 1},
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q3_FY26.pdf", "Target_Beat": 0},
    {"Ticker": "HDFCBANK", "File": "HDFCBANK_Q4_FY26.pdf", "Target_Beat": 1}
]

df = pd.DataFrame(data)
file_path = "financial_labels.csv"
df.to_csv(file_path, index=False)

print(file_path)