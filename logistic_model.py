import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# ==========================================
# 1. LOAD AND MERGE DATA
# ==========================================
print("Loading datasets...")
signals_df = pd.read_csv("final_tone_signals.csv")
labels_df = pd.read_csv("financial_labels.csv")

# Merge on Ticker and File so the labels align perfectly with the signals
df = pd.merge(signals_df, labels_df, on=["Ticker", "File"])

# Drop the baseline quarters (Q1 FY25) because they have no QoQ Delta
df = df.dropna(subset=["Delta_FinBERT"]).reset_index(drop=True)

print(f"Data merged successfully. Training on {len(df)} quarters with valid QoQ deltas.\n")

# ==========================================
# 2. WALK-FORWARD TRAIN/TEST SPLIT
# ==========================================
# CRITICAL INTERVIEW DEFENSE: We do NOT use random train_test_split. 
# We split chronologically to avoid look-ahead bias.
split_index = int(len(df) * 0.70)  # 70% Train, 30% Test

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

features = ["Delta_Hedging", "Delta_LM_Sentiment", "Delta_FinBERT"]

X_train = train_df[features]
y_train = train_df["Target_Beat"]

X_test = test_df[features]
y_test = test_df["Target_Beat"]

# ==========================================
# 3. TRAIN THE MODEL
# ==========================================
print("Training Logistic Regression Model...")
clf = LogisticRegression(class_weight="balanced", random_state=42)
clf.fit(X_train, y_train)

# ==========================================
# 4. EVALUATE AGAINST BASELINE
# ==========================================
# Predict using our model
y_pred = clf.predict(X_test)
model_acc = accuracy_score(y_test, y_pred)

# Calculate Naive Baseline (Always predicting the majority class from training data)
majority_class = y_train.mode()[0]
naive_preds = [majority_class] * len(y_test)
baseline_acc = accuracy_score(y_test, naive_preds)

print("\n========================================")
print("📊 MODEL PERFORMANCE vs BASELINE")
print("========================================")
print(f"Naive Baseline Accuracy:  {baseline_acc * 100:.2f}%")
print(f"Tone-Shift Model Accuracy: {model_acc * 100:.2f}%\n")

if model_acc > baseline_acc:
    print("✅ SUCCESS: The NLP signal outperformed the naive baseline (Alpha generated).")
else:
    print("⚠️ The NLP signal did not beat the baseline on this small sample.")

print("\n========================================")
print("🔍 INTERPRETING COEFFICIENTS")
print("========================================")
# Print coefficients to show the relationship between language and earnings
for feature, coef in zip(features, clf.coef_[0]):
    direction = "Positively" if coef > 0 else "Negatively"
    print(f"{feature}: {coef:+.4f} ({direction} correlated with beating earnings)")