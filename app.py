
# app.py

import streamlit as st
import matplotlib.pyplot as plt
import shap

from engine import (
    data,
    X,
    metrics,
    explainer,
)


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    layout="wide",
    page_title="FinShield Engine",
)


st.title("FinShield — AML/Fraud Detection & Risk Scoring Engine")


# =========================================================
# METRICS
# =========================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Records Processed",
    f"{len(data):,}"
)

col2.metric(
    "ROC-AUC",
    f"{metrics['roc_auc']:.4f}"
)

col3.metric(
    "PR-AUC",
    f"{metrics['pr_auc']:.4f}"
)

col4.metric(
    "High-Risk Alerts",
    f"{len(data[data['Risk_Tier'] == 'High Risk (Tier 3)'])}"
)


st.markdown("---")


# =========================================================
# MAIN LAYOUT
# =========================================================

left_col, right_col = st.columns([3, 2])


# =========================================================
# TABLE
# =========================================================

with left_col:

    st.subheader("Real-Time Risk Alert Ledger")

    filter_tier = st.selectbox(
        "Filter Risk Tier",
        [
            'All',
            'High Risk (Tier 3)',
            'Medium Risk (Tier 2)',
            'Low Risk (Tier 1)',
        ]
    )

    filtered_df = (
        data if filter_tier == 'All'
        else data[data['Risk_Tier'] == filter_tier]
    )

    display_cols = [
        'TransactionID',
        'TransactionAmt',
        'Risk_Score',
        'Risk_Tier',
        'XGB_Prob',
    ]

    display_cols = [
        col for col in display_cols
        if col in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[display_cols]
        .sort_values(by='Risk_Score', ascending=False),
        height=500,
        width='stretch',
    )


# =========================================================
# SHAP INVESTIGATION PANEL
# =========================================================

with right_col:

    st.subheader("SHAP Explainability & Risk Triage")

    min_id = int(data['TransactionID'].min())
    max_id = int(data['TransactionID'].max())

    selected_id = st.number_input(
        "Enter TransactionID",
        min_value=min_id,
        max_value=max_id,
        value=min_id,
    )

    matching_rows = data[data['TransactionID'] == selected_id]

    if not matching_rows.empty:

        row_idx = matching_rows.index[0]
        row_data = data.loc[row_idx]

        tier = row_data['Risk_Tier']

        if "High" in tier:
            st.error(
                f"ALERT: {tier} | Risk Score: {row_data['Risk_Score']:.2%}"
            )

        elif "Medium" in tier:
            st.warning(
                f"MONITOR: {tier} | Risk Score: {row_data['Risk_Score']:.2%}"
            )

        else:
            st.success(
                f"CLEAR: {tier} | Risk Score: {row_data['Risk_Score']:.2%}"
            )

        st.markdown("### Feature Contributions")

        single_row = X.iloc[[row_idx]]

        shap_values = explainer(single_row)

        fig, ax = plt.subplots(figsize=(7, 4))

        shap.plots.bar(
            shap_values[0],
            show=False,
        )

        plt.tight_layout()

        st.pyplot(fig)

    else:
        st.info("Transaction ID not found")


# =========================================================
# RISK DISTRIBUTION
# =========================================================

st.markdown("---")

st.subheader("Fraud Risk Score Distribution")

fig, ax = plt.subplots(figsize=(10, 4))

ax.hist(
    data['Risk_Score'],
    bins=50,
)

ax.set_xlabel("Risk Score")
ax.set_ylabel("Frequency")

st.pyplot(fig)