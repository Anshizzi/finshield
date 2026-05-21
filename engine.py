# engine.py
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import IsolationForest
import shap

def load_and_engineer_data():
    np.random.seed(42)
    n_records = 10000
    
    # 1. Core Data generation
    generated_data = pd.DataFrame({
        'TransactionID': range(100000, 100000 + n_records),
        'TransactionAmt': np.random.exponential(scale=100, size=n_records),
        'ProductCD': np.random.choice(['W', 'H', 'C', 'M', 'R'], size=n_records),
        'card1': np.random.randint(1000, 20000, size=n_records),
        'dist1': np.random.exponential(scale=50, size=n_records),
    })
    
    # 2. Statistical Moments
    generated_data['Amt_Mean_Card'] = generated_data.groupby('card1')['TransactionAmt'].transform('mean')
    generated_data['Amt_Std_Card'] = generated_data.groupby('card1')['TransactionAmt'].transform('std').fillna(0)
    generated_data['Amt_ZScore'] = (generated_data['TransactionAmt'] - generated_data['Amt_Mean_Card']) / (generated_data['Amt_Std_Card'] + 1e-5)
    
    # 3. Graph proxy (Frequency tracking)
    generated_data['Card_Degree_Centrality'] = generated_data.groupby('card1')['TransactionID'].transform('count') / n_records
    
    # 4. Behavioral Profiling
    generated_data['Time_Delta'] = np.random.exponential(scale=10, size=n_records)
    generated_data['Rolling_Trans_30min'] = np.random.randint(1, 5, size=n_records) 

    # Synthetic label logic
    anomaly_score = (generated_data['Amt_ZScore'].abs() * 0.5) + (generated_data['Rolling_Trans_30min'] * 0.5)
    generated_data['isFraud'] = (anomaly_score > np.percentile(anomaly_score, 95)).astype(int)
    
    return generated_data

# Execute pipeline steps
data = load_and_engineer_data()
features = ['TransactionAmt', 'Amt_Mean_Card', 'Amt_ZScore', 'Card_Degree_Centrality', 'Rolling_Trans_30min']
X = data[features]
y = data['isFraud']

def train_models(X, y):
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest.fit(X)
    
    xgb_model = xgb.XGBClassifier(n_estimators=50, max_depth=4, random_state=42)
    xgb_model.fit(X, y)
    
    explainer = shap.TreeExplainer(xgb_model)
    return iso_forest, xgb_model, explainer

iso_forest, xgb_model, explainer = train_models(X, y)

def calculate_bayesian_risk(xgb_prob, iforest_anomaly):
    prior_fraud = 0.034
    if iforest_anomaly == 1 and xgb_prob > 0.7:
        likelihood = 0.95
    elif xgb_prob > 0.5:
        likelihood = 0.75
    elif iforest_anomaly == 1:
        likelihood = 0.40
    else:
        likelihood = 0.05
        
    marginal = (likelihood * prior_fraud) + (0.05 * (1 - prior_fraud))
    return (likelihood * prior_fraud) / marginal

# Populate operational metrics
data['XGB_Prob'] = xgb_model.predict_proba(X)[:, 1]
data['IF_Anomaly'] = iso_forest.predict(X)
data['IF_Anomaly'] = data['IF_Anomaly'].map({1: 0, -1: 1})

data['Risk_Score'] = data.apply(lambda row: calculate_bayesian_risk(row['XGB_Prob'], row['IF_Anomaly']), axis=1)

def assign_tier(score):
    if score > 0.75: return 'High Risk (Tier 3)'
    if score > 0.35: return 'Medium Risk (Tier 2)'
    return 'Low Risk (Tier 1)'

data['Risk_Tier'] = data['Risk_Score'].apply(assign_tier)