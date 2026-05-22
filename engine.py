import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import networkx as nx
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# LOAD + FEATURE ENGINEERING

def load_and_engineer_data():

    transaction_df = pd.read_csv("data/train_transaction.csv")

    # Optional identity merge if file exists
    try:
        identity_df = pd.read_csv("data/train_identity.csv")
        data = transaction_df.merge(identity_df, on="TransactionID", how="left")
    except:
        data = transaction_df.copy()

    # Reduce memory usage for local systems
    data = data.sample(n=min(100000, len(data)), random_state=42)

    # BASIC CLEANING
    numeric_cols = data.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        data[col] = data[col].fillna(data[col].median())

    categorical_cols = data.select_dtypes(include=["object"]).columns

    for col in categorical_cols:
        data[col] = data[col].fillna("UNKNOWN")
        data[col] = data[col].astype("category").cat.codes

    # FEATURE ENGINEERING

    # Statistical Moments
    if 'card1' in data.columns:
        data['Amt_Mean_Card'] = data.groupby('card1')['TransactionAmt'].transform('mean')
        data['Amt_Std_Card'] = data.groupby('card1')['TransactionAmt'].transform('std').fillna(0)

        data['Amt_ZScore'] = (
            (data['TransactionAmt'] - data['Amt_Mean_Card']) /
            (data['Amt_Std_Card'] + 1e-5)
        )

    else:
        data['Amt_Mean_Card'] = data['TransactionAmt'].mean()
        data['Amt_Std_Card'] = data['TransactionAmt'].std()
        data['Amt_ZScore'] = 0

    # TEMPORAL / BEHAVIORAL FEATURES
    if 'TransactionDT' in data.columns:

        data = data.sort_values('TransactionDT')

        if 'card1' in data.columns:
            data['Rolling_Trans_10'] = (
                data.groupby('card1')
                .cumcount() + 1
            )

            data['Rolling_Amt_Mean'] = (
                data.groupby('card1')['TransactionAmt']
                .transform(lambda x: x.rolling(10, min_periods=1).mean())
            )

            data['Velocity_Score'] = (
                data['TransactionAmt'] /
                (data['Rolling_Amt_Mean'] + 1e-5)
            )

    else:
        data['Rolling_Trans_10'] = 1
        data['Rolling_Amt_Mean'] = data['TransactionAmt']
        data['Velocity_Score'] = 1

    # GRAPH FEATURES

    if 'card1' in data.columns and 'addr1' in data.columns:

        graph_sample = data[['card1', 'addr1']].dropna().head(5000)

        G = nx.Graph()

        for _, row in graph_sample.iterrows():
            G.add_edge(f"card_{row['card1']}", f"addr_{row['addr1']}")

        degree_centrality = nx.degree_centrality(G)

        data['Card_Degree_Centrality'] = data['card1'].apply(
            lambda x: degree_centrality.get(f"card_{x}", 0)
        )

    else:
        data['Card_Degree_Centrality'] = 0

    # TARGET
    y = data['isFraud']

    feature_cols = [
        'TransactionAmt',
        'Amt_Mean_Card',
        'Amt_ZScore',
        'Rolling_Trans_10',
        'Velocity_Score',
        'Card_Degree_Centrality',
    ]

    feature_cols = [col for col in feature_cols if col in data.columns]

    X = data[feature_cols]

    return data, X, y


# TRAINING
def train_models(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # Isolation Forest
    iso_forest = IsolationForest(
        contamination=0.03,
        random_state=42,
    )

    iso_forest.fit(X_train)

    # XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
    )

    xgb_model.fit(X_train, y_train)

    # Predictions
    probs = xgb_model.predict_proba(X_test)[:, 1]
    preds = xgb_model.predict(X_test)

    # Metrics
    roc_auc = roc_auc_score(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)

    # SHAP Explainer
    explainer = shap.TreeExplainer(xgb_model)

    # Save models
    joblib.dump(xgb_model, 'xgb_model.pkl')
    joblib.dump(iso_forest, 'isolation_forest.pkl')

    metrics = {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': cm,
    }

    return (
        iso_forest,
        xgb_model,
        explainer,
        metrics,
        X_train,
        X_test,
        y_train,
        y_test,
    )


# BAYESIAN RISK ENGINE
def calculate_bayesian_risk(xgb_prob, iforest_anomaly):

    prior_fraud = 0.034

    if iforest_anomaly == 1 and xgb_prob > 0.80:
        likelihood = 0.97

    elif xgb_prob > 0.60:
        likelihood = 0.82

    elif iforest_anomaly == 1:
        likelihood = 0.45

    else:
        likelihood = 0.05

    marginal = (
        (likelihood * prior_fraud) +
        (0.05 * (1 - prior_fraud))
    )

    posterior = (
        (likelihood * prior_fraud) /
        marginal
    )

    return posterior


# EXECUTION PIPELINE
data, X, y = load_and_engineer_data()

(
    iso_forest,
    xgb_model,
    explainer,
    metrics,
    X_train,
    X_test,
    y_train,
    y_test,
) = train_models(X, y)


# PREDICTIONS + RISK TIERING
all_probs = xgb_model.predict_proba(X)[:, 1]

if_preds = iso_forest.predict(X)
if_preds = np.where(if_preds == -1, 1, 0)


data['XGB_Prob'] = all_probs

data['IF_Anomaly'] = if_preds


data['Risk_Score'] = data.apply(
    lambda row: calculate_bayesian_risk(
        row['XGB_Prob'],
        row['IF_Anomaly'],
    ),
    axis=1,
)


def assign_tier(score):

    if score > 0.75:
        return 'High Risk (Tier 3)'

    elif score > 0.35:
        return 'Medium Risk (Tier 2)'

    return 'Low Risk (Tier 1)'



data['Risk_Tier'] = data['Risk_Score'].apply(assign_tier)

