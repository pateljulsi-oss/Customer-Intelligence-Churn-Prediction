
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.io as pio

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "tuned_xgboost_pipeline.pkl"
REPORT_PATH = ROOT / "reports"

# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Intelligence | Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Use a consistent light theme for every Plotly chart.
pio.templates.default = "plotly_white"

# --------------------------------------------------
# 3. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
/* --------------------------------------------------
   GLOBAL LIGHT THEME
-------------------------------------------------- */
:root {
    color-scheme: light;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background-color: #F8F7F4 !important;
    color: #20242B !important;
}

/* Keep the top toolbar light and visually quiet. */
[data-testid="stHeader"] {
    background-color: #F8F7F4 !important;
}

/* --------------------------------------------------
   MAIN CONTENT TYPOGRAPHY
-------------------------------------------------- */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #172A46 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] .stMarkdown,
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
    color: #5F6B7A !important;
    opacity: 1 !important;
}

/* Overview title and subtitle HTML blocks. */
.main-title {
    color: #172A46 !important;
    font-size: 2rem;
    line-height: 1.25;
    font-weight: 750;
    margin: 0 0 0.35rem 0;
}

.subtitle {
    color: #66758A !important;
    font-size: 1rem;
    margin: 0 0 1.25rem 0;
}

/* --------------------------------------------------
   KPI CARDS
-------------------------------------------------- */
.metric-card {
    background: #FFFFFF !important;
    border: 1px solid #E7E5E0;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    min-height: 104px;
    box-shadow: 0 2px 8px rgba(23, 42, 70, 0.04);
}

.metric-label {
    color: #66758A !important;
    font-size: 0.9rem;
    margin-bottom: 0.45rem;
}

.metric-value {
    color: #172A46 !important;
    font-size: 1.8rem;
    line-height: 1.2;
    font-weight: 750;
}

/* --------------------------------------------------
   SIDEBAR
-------------------------------------------------- */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background-color: #172A46 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #E7EDF5 !important;
}

/* --------------------------------------------------
   INPUTS, TABLES AND METRICS
-------------------------------------------------- */
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] label {
    color: #34445C !important;
    opacity: 1 !important;
}

[data-testid="stMain"] input,
[data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #20242B !important;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #FFFFFF !important;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E7E5E0;
    border-radius: 12px;
    padding: 0.8rem;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #172A46 !important;
}

/* Alerts remain readable without changing their meaning. */
[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 4. LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_required_features():
    with open(REPORT_PATH / "required_features.json") as f:
        return json.load(f)


@st.cache_data
def load_reports():
    models = pd.read_csv(
        REPORT_PATH / "model_comparison.csv"
    )

    importance = pd.read_csv(
        REPORT_PATH / "feature_importance.csv"
    )

    retention = pd.read_csv(
        REPORT_PATH / "retention_scenarios.csv"
    )

    return models, importance, retention


try:
    df = load_data()
    model = load_model()
    required_features = load_required_features()
    model_results, feature_importance, retention = load_reports()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# --------------------------------------------------
# 5. PREPARE CUSTOMER DATA
# --------------------------------------------------

df["Churn"] = df["Churn"].astype(str).str.strip()

total_customers = len(df)

churned = (df["Churn"] == "Yes").sum()
retained = (df["Churn"] == "No").sum()

churn_rate = churned / total_customers * 100
retention_rate = retained / total_customers * 100


# --------------------------------------------------
# 6. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("# CUSTOMER")
st.sidebar.markdown("## INTELLIGENCE")
st.sidebar.caption("Churn Analytics Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Business Overview",
        "Churn Analysis",
        "Model Performance",
        "Churn Drivers",
        "Churn Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Powered by Machine Learning")
st.sidebar.caption("XGBoost | Python | Streamlit")


# --------------------------------------------------
# 7. BUSINESS OVERVIEW
# --------------------------------------------------

if page == "Business Overview":

    st.markdown(
        '<div class="main-title">Customer Intelligence Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understand customer behaviour, '
        'monitor churn and support retention decisions.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        (col1, "Total Customers", f"{total_customers:,}"),
        (col2, "Churn Rate", f"{churn_rate:.2f}%"),
        (col3, "Retained Customers", f"{retained:,}"),
        (col4, "Churned Customers", f"{churned:,}")
    ]

    for col, label, value in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Churn Distribution")

        churn_counts = df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Status", "Customers"]

        fig = px.pie(
            churn_counts,
            names="Status",
            values="Customers",
            hole=0.65,
            color="Status",
            color_discrete_map={
                "Yes": "#E76F51",
                "No": "#72C6A5"
            }
        )

        fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Customer Retention Overview")

        retention_data = pd.DataFrame({
            "Status": ["Retained", "Churned"],
            "Percentage": [retention_rate, churn_rate]
        })

        fig = px.bar(
            retention_data,
            x="Status",
            y="Percentage",
            color="Status",
            text_auto=".2f",
            color_discrete_map={
                "Retained": "#72C6A5",
                "Churned": "#E76F51"
            }
        )

        fig.update_layout(
            showlegend=False,
            yaxis_title="Percentage (%)"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Business Insights")

    st.info(
        f"The dataset contains {total_customers:,} customers, "
        f"with a churn rate of {churn_rate:.2f}%. "
        "Customer retention should be a key business priority."
    )


# --------------------------------------------------
# 8. CHURN ANALYSIS
# --------------------------------------------------

elif page == "Churn Analysis":

    st.markdown("# Customer Churn Analysis")

    st.write(
        "Explore customer churn behaviour across "
        "different demographic and service categories."
    )

    selected_feature = st.selectbox(
        "Select customer category",
        [
            "Contract",
            "InternetService",
            "PaymentMethod",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "TechSupport",
            "OnlineSecurity"
        ]
    )

    analysis = (
        df.groupby([selected_feature, "Churn"])
        .size()
        .reset_index(name="Customers")
    )

    fig = px.bar(
        analysis,
        x=selected_feature,
        y="Customers",
        color="Churn",
        barmode="group",
        color_discrete_map={
            "Yes": "#E76F51",
            "No": "#72C6A5"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Churn Percentage by Category")

    category_churn = (
        df.groupby(selected_feature)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    st.dataframe(
        category_churn.round(2),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# 9. MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.markdown("# Machine Learning Performance")

    st.write(
        "Compare the three classification algorithms "
        "used in our churn prediction project."
    )

    st.dataframe(
        model_results.round(4),
        use_container_width=True,
        hide_index=True
    )

    metrics_to_plot = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    selected_metric = st.selectbox(
        "Select evaluation metric",
        metrics_to_plot
    )

    fig = px.bar(
        model_results,
        x="Model",
        y=selected_metric,
        color="Model",
        text_auto=".3f"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=[0, 1]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tuned XGBoost Performance")

    st.metric("Test ROC-AUC", "0.8473")
    st.metric("Optimized threshold", "0.6314")


# --------------------------------------------------
# 10. CHURN DRIVERS
# --------------------------------------------------

elif page == "Churn Drivers":

    st.markdown("# Key Churn Drivers")

    st.write(
        "Explore the features that contribute most "
        "to churn predictions."
    )

    top_n = st.slider(
        "Number of important features",
        min_value=5,
        max_value=15,
        value=10
    )

    top_features = feature_importance.head(top_n)

    fig = px.bar(
        top_features.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=["#72C6A5", "#E76F51"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("SHAP Analysis")

    st.info(
        "The saved feature importance chart shows "
        "which features the model relies on most. "
        "For directional explanations, refer to the "
        "SHAP summary plot generated in the notebook."
    )

    st.dataframe(
        feature_importance.head(15),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# 11. CUSTOMER CHURN PREDICTION
# --------------------------------------------------

elif page == "Churn Prediction":

    st.markdown("# Customer Churn Prediction")

    st.write(
        "Upload customer records to estimate their "
        "churn probabilities using the trained XGBoost model."
    )

    st.info(
        "Upload a CSV containing the same original "
        "customer features used during model training."
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"]
    )

    threshold = st.slider(
        "Churn probability threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.6314,
        step=0.01
    )

    if uploaded_file is not None:

        uploaded_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Customer Data")

        st.dataframe(
            uploaded_df.head(),
            use_container_width=True
        )

        if st.button("Predict Customer Churn"):

            prediction_df = uploaded_df.drop(
                columns=["customerID", "Churn"],
                errors="ignore"
            ).copy()

            if "TotalCharges" in prediction_df.columns:
                prediction_df["TotalCharges"] = pd.to_numeric(
                    prediction_df["TotalCharges"],
                    errors="coerce"
                )

            missing_columns = [
                col for col in required_features
                if col not in prediction_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            else:

                prediction_df = prediction_df[required_features]

                probabilities = model.predict_proba(
                    prediction_df
                )[:, 1]

                predictions = (
                    probabilities >= threshold
                ).astype(int)

                results = uploaded_df.copy()

                results["Churn Probability (%)"] = (
                    probabilities * 100
                ).round(2)

                results["Predicted Churn"] = [
                    "Yes" if value == 1 else "No"
                    for value in predictions
                ]

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                churn_count = int(predictions.sum())

                st.metric(
                    "Customers predicted to churn",
                    churn_count
                )

                st.download_button(
                    "Download Prediction Results",
                    data=results.to_csv(index=False),
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )

