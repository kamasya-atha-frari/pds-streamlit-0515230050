"""
Online Shoppers Purchasing Intention — Classification Web Application
Programming for Data Science Term Project
Dataset: UCI Machine Learning Repository (ID: 468)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Shoppers Purchasing Intention",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Constants & Feature Definitions
# ---------------------------------------------------------------------------
DATASET_URL = (
    "https://archive.ics.uci.edu/dataset/468/"
    "online+shoppers+purchasing+intention+dataset"
)

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

CATEGORICAL_FEATURES = ["Month", "VisitorType", "Weekend"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "Revenue"

MODEL_OPTIONS = [
    "Random Forest Classifier",
    "k-Nearest Neighbors (kNN)",
]

FEATURE_DESCRIPTIONS = {
    "Administrative": "Number of administrative account-management pages visited in the session.",
    "Administrative_Duration": "Total time (seconds) spent on administrative pages.",
    "Informational": "Number of informational pages (e.g., about us, shipping, FAQ) visited.",
    "Informational_Duration": "Total time (seconds) spent on informational pages.",
    "ProductRelated": "Number of product-related pages viewed during the session.",
    "ProductRelated_Duration": "Total time (seconds) spent browsing product-related pages.",
    "BounceRates": "Average Google Analytics bounce rate of pages visited (single-page exits without interaction).",
    "ExitRates": "Average Google Analytics exit rate of pages visited (percentage of sessions ending on that page).",
    "PageValues": "Average monetary value assigned to pages visited prior to completing an e-commerce transaction.",
    "SpecialDay": "Closeness of the visit date to a special shopping day (e.g., Valentine's Day, Mother's Day; 0 to 1).",
    "OperatingSystems": "Encoded identifier for the visitor's operating system.",
    "Browser": "Encoded identifier for the visitor's web browser.",
    "Region": "Encoded geographic region from which the session originated.",
    "TrafficType": "Encoded traffic source / marketing channel (e.g., banner, SMS, direct).",
    "Month": "Month of the year in which the session took place.",
    "VisitorType": "Visitor category: Returning_Visitor, New_Visitor, or Other.",
    "Weekend": "Boolean indicator of whether the session occurred on a weekend.",
    "Revenue": "Target variable: 1 if the session ended with a purchase transaction, 0 otherwise.",
}


# ---------------------------------------------------------------------------
# Cached Data Loading & Model Training
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Fetching Online Shoppers dataset from UCI ML Repository...")
def load_data() -> pd.DataFrame:
    """Fetch UCI dataset ID 468 and normalize target & categorical types safely."""
    dataset = fetch_ucirepo(id=468)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()

    # Extract target series and convert strictly to integer 0 / 1
    if TARGET_COL in targets.columns:
        y_raw = targets[TARGET_COL]
    else:
        y_raw = targets.iloc[:, 0]

    if pd.api.types.is_bool_dtype(y_raw):
        y = y_raw.astype(int)
    elif pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.astype(int)
    else:
        y = (
            y_raw.astype(str)
            .str.strip()
            .str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0})
            .astype(int)
        )

    df = features[ALL_FEATURES].copy()

    # Normalize Weekend to string "True"/"False" while preserving any NaNs so
    # SimpleImputer + OneHotEncoder operate cleanly across pandas & sklearn versions.
    df["Weekend"] = df["Weekend"].map(
        {
            True: "True",
            False: "False",
            "True": "True",
            "False": "False",
            "TRUE": "True",
            "FALSE": "False",
            1: "True",
            0: "False",
        }
    )

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")

    df[TARGET_COL] = y.values
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build leakage-free ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


@st.cache_resource(show_spinner="Training classification pipeline...")
def train_model(model_name: str) -> dict:
    """Split data with stratification (80/20) BEFORE preprocessing and train pipeline."""
    df = load_data()
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].copy()

    # Strict anti-leakage: perform stratified 80/20 split BEFORE any fitting
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    if model_name == "Random Forest Classifier":
        classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_name == "k-Nearest Neighbors (kNN)":
        classifier = KNeighborsClassifier(n_neighbors=7)
    else:
        raise ValueError(f"Unsupported model selection: {model_name}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )

    # Fit preprocessor + classifier strictly on training data
    pipeline.fit(X_train, y_train)

    # Evaluate once on untouched test set
    y_pred = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    error_rate = 1.0 - accuracy
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Purchase (0)", "Purchase (1)"],
        output_dict=True,
    )

    return {
        "model_name": model_name,
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": accuracy,
        "error_rate": error_rate,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def clean_feature_names(raw_names: np.ndarray) -> list[str]:
    """Strip ColumnTransformer prefixes ('num__', 'cat__') for readability."""
    cleaned = []
    for name in raw_names:
        if name.startswith("num__"):
            cleaned.append(name[len("num__") :])
        elif name.startswith("cat__"):
            cleaned.append(name[len("cat__") :])
        else:
            cleaned.append(str(name))
    return cleaned


def to_dense_array(matrix) -> np.ndarray:
    """Convert sparse matrix to dense NumPy array if needed."""
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


# ---------------------------------------------------------------------------
# Load Data & Train Models
# ---------------------------------------------------------------------------
df = load_data()

# ---------------------------------------------------------------------------
# Sidebar Controls & Live Model Metrics
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛒 Model Controls")
    st.caption("Online Shoppers Purchasing Intention (UCI ID: 468)")

    selected_model = st.radio(
        "Select Classification Model",
        options=MODEL_OPTIONS,
        index=0,
        help=(
            "Switch between Random Forest (n_estimators=100, random_state=42) "
            "and k-Nearest Neighbors (n_neighbors=7). Both share the identical "
            "leakage-free preprocessing pipeline."
        ),
    )

    active_result = train_model(selected_model)
    rf_result = (
        active_result
        if selected_model == "Random Forest Classifier"
        else train_model("Random Forest Classifier")
    )
    knn_result = (
        active_result
        if selected_model == "k-Nearest Neighbors (kNN)"
        else train_model("k-Nearest Neighbors (kNN)")
    )

    st.divider()
    st.subheader("Test Set Performance")
    st.metric(
        label="Test Accuracy",
        value=f"{active_result['accuracy']:.2%}",
        help="Fraction of test-set sessions classified correctly.",
    )
    st.metric(
        label="Test Error Rate (1 − Accuracy)",
        value=f"{active_result['error_rate']:.2%}",
        help="Misclassification rate on the untouched 20% stratified test split.",
    )

    st.divider()
    st.markdown(
        f"""
        **Pipeline Safeguards**
        - **Split:** 80% Train ({len(active_result['X_train']):,}) / 20% Test ({len(active_result['X_test']):,})
        - **Stratified:** Yes (`random_state=42`)
        - **Predictors:** {len(NUMERIC_FEATURES)} Numeric + {len(CATEGORICAL_FEATURES)} Categorical
        - **Leakage Check:** Preprocessors fit strictly on training fold
        """
    )

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("Online Shoppers Purchasing Intention Analysis & Prediction")
st.markdown(
    "Interactive machine learning application exploring e-commerce browsing behavior "
    "and predicting session purchase intent using the "
    f"[UCI Online Shoppers Purchasing Intention Dataset (ID: 468)]({DATASET_URL})."
)

# ---------------------------------------------------------------------------
# 6-Tab Application Layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)

# ===========================================================================
# TAB 1: DATA OVERVIEW
# ===========================================================================
with tab1:
    st.header("Data Overview")

    st.markdown(
        f"""
        - **Dataset Name:** Online Shoppers Purchasing Intention Dataset (UCI ID: `468`)
        - **Source:** [UCI Machine Learning Repository — Online Shoppers Purchasing Intention Dataset]({DATASET_URL})
        - **What Each Row Represents:** Each of the **{df.shape[0]:,} rows** represents a single
          unique e-commerce user session belonging to a different user over a 1-year period.
          Sampling one session per user prevents the dataset from being biased toward any
          specific marketing campaign, special holiday, user profile, or narrow time window.
        """
    )

    st.subheader("Business Problem & Why It Matters Today")
    st.info(
        "In modern e-commerce, the vast majority of online store visits end without a completed "
        "transaction—global conversion rates typically sit in the low single digits to mid-teens. "
        "Accurately predicting purchasing intention in real time enables retailers to personalize "
        "page experiences, trigger timely retention offers (such as targeted discounts or live "
        "support) before high-intent shoppers abandon their carts, and allocate digital "
        "advertising spend more efficiently toward high-conversion traffic segments."
    )

    # Dataset Shape KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sessions (Rows)", f"{df.shape[0]:,}")
    c2.metric("Total Columns", f"{df.shape[1]}")
    c3.metric("Numeric Predictors", f"{len(NUMERIC_FEATURES)}")
    c4.metric("Categorical Predictors", f"{len(CATEGORICAL_FEATURES)}")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(15), width="stretch")

    # Data Types & Variable Definitions
    col_types, col_defs = st.columns([1, 2])
    with col_types:
        st.subheader("Data Types")
        dtype_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Role": [
                    "Target (Binary 0/1)"
                    if col == TARGET_COL
                    else (
                        "Numeric Predictor"
                        if col in NUMERIC_FEATURES
                        else "Categorical Predictor"
                    )
                    for col in df.columns
                ],
                "Dtype": [str(df[col].dtype) for col in df.columns],
                "Unique Values": [df[col].nunique() for col in df.columns],
            }
        )
        st.dataframe(dtype_df, width="stretch", hide_index=True)

    with col_defs:
        st.subheader("Target & Predictor Definitions")
        defs_df = pd.DataFrame(
            {
                "Feature": list(FEATURE_DESCRIPTIONS.keys()),
                "Category": [
                    "Target"
                    if k == TARGET_COL
                    else ("Numeric" if k in NUMERIC_FEATURES else "Categorical")
                    for k in FEATURE_DESCRIPTIONS
                ],
                "Description": list(FEATURE_DESCRIPTIONS.values()),
            }
        )
        st.dataframe(defs_df, width="stretch", hide_index=True)

    # Summary Statistics
    st.subheader("Descriptive Statistics (`describe()`)")
    st.markdown("**Numeric Features Summary**")
    st.dataframe(df[NUMERIC_FEATURES].describe().T.round(3), width="stretch")

    st.markdown("**Categorical Features Summary**")
    st.dataframe(df[CATEGORICAL_FEATURES].describe().T, width="stretch")

    # Target Class Distribution
    st.subheader("Target Class Distribution (`Revenue`)")
    class_counts = df[TARGET_COL].value_counts().sort_index()
    class_pct = df[TARGET_COL].value_counts(normalize=True).sort_index() * 100
    dist_df = pd.DataFrame(
        {
            "Revenue Class": ["0 — No Purchase", "1 — Purchase"],
            "Session Count": [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))],
            "Percentage (%)": [round(float(class_pct.get(0, 0.0)), 2), round(float(class_pct.get(1, 0.0)), 2)],
        }
    )

    col_dist_table, col_dist_chart = st.columns([1, 2])
    with col_dist_table:
        st.dataframe(dist_df, width="stretch", hide_index=True)
        st.markdown(
            f"Only **{dist_df.loc[1, 'Percentage (%)']:.2f}%** of sessions result in a purchase "
            f"(**{dist_df.loc[1, 'Session Count']:,}** out of **{len(df):,}**). "
            "Because the target is imbalanced, using a **stratified** train-test split is "
            "essential so that both training and test sets preserve the exact class ratio."
        )

    with col_dist_chart:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        palette = ["#4C72B0", "#55A868"]
        sns.barplot(
            data=dist_df,
            x="Revenue Class",
            y="Session Count",
            hue="Revenue Class",
            palette=palette,
            legend=False,
            ax=ax,
        )
        for idx, row in dist_df.iterrows():
            ax.text(
                idx,
                row["Session Count"] + 180,
                f"{row['Session Count']:,} ({row['Percentage (%)']:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_title("Distribution of Target Variable (Revenue)", fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Number of Sessions")
        ax.set_ylim(0, dist_df["Session Count"].max() * 1.15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ===========================================================================
# TAB 2: DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.header("Exploratory Data Visualization")
    st.markdown(
        "The charts below explore how session value, browsing duration, and bounce/exit "
        "behavior differ between non-purchasing (`Revenue = 0`) and purchasing (`Revenue = 1`) sessions."
    )

    plot_df = df.copy()
    plot_df["Revenue_Label"] = plot_df[TARGET_COL].map(
        {0: "No Purchase (0)", 1: "Purchase (1)"}
    )
    class_palette = {"No Purchase (0)": "#4C72B0", "Purchase (1)": "#DD8452"}

    # --- Chart 1: Box Plot (PageValues by Revenue) ---
    st.subheader("1. Box Plot: PageValues Across Revenue Classes")
    col_v1, col_t1 = st.columns([2, 1])
    with col_v1:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        sns.boxplot(
            data=plot_df,
            x="Revenue_Label",
            y="PageValues",
            hue="Revenue_Label",
            palette=class_palette,
            legend=False,
            width=0.5,
            fliersize=3,
            ax=ax,
        )
        ax.set_title("PageValues Distribution by Purchase Outcome", fontsize=12, fontweight="bold")
        ax.set_xlabel("Session Outcome (Revenue)")
        ax.set_ylabel("PageValues")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_t1:
        med_no = df.loc[df[TARGET_COL] == 0, "PageValues"].median()
        med_yes = df.loc[df[TARGET_COL] == 1, "PageValues"].median()
        mean_no = df.loc[df[TARGET_COL] == 0, "PageValues"].mean()
        mean_yes = df.loc[df[TARGET_COL] == 1, "PageValues"].mean()
        st.markdown("#### Chart Interpretation")
        st.markdown(
            f"This box plot compares the distribution of `PageValues` between sessions that did not "
            f"end in a purchase and those that generated revenue. We observe a striking separation: "
            f"non-purchasing sessions cluster tightly near zero (median `{med_no:.2f}`, mean `{mean_no:.2f}`), "
            f"whereas purchasing sessions display substantially higher page values (median `{med_yes:.2f}`, "
            f"mean `{mean_yes:.2f}`) with a much wider interquartile range. For our classification "
            f"problem, this strong vertical separation indicates that `PageValues` is a highly "
            f"discriminative predictor capable of cleanly separating buyers from non-buyers."
        )

    st.divider()

    # --- Chart 2: Interactive Histogram with KDE ---
    st.subheader("2. Interactive Histogram with KDE")
    hist_feature = st.selectbox(
        "Select a continuous session metric to inspect:",
        options=[
            "BounceRates",
            "ExitRates",
            "ProductRelated_Duration",
            "Administrative_Duration",
        ],
        index=0,
    )

    hist_explanations = {
        "BounceRates": (
            "This histogram with KDE overlays shows the distribution of `BounceRates` split by "
            "purchase outcome. Purchasing sessions are heavily concentrated near `0.00` bounce rate, "
            "while non-purchasing sessions exhibit a noticeably longer right tail extending up to `0.20` "
            "(where visitors leave immediately after viewing a single page). For classification, elevated "
            "bounce rates provide a clear negative signal that strongly lowers the probability of a purchase."
        ),
        "ExitRates": (
            "This histogram with KDE compares `ExitRates` for purchasing and non-purchasing sessions. "
            "Converting visitors cluster tightly at very low exit rates (mostly below `0.04`), whereas "
            "non-converting visitors spread widely across moderate and high exit rates up to `0.20`. "
            "This distributional shift makes `ExitRates` a valuable classifier feature for flagging "
            "sessions with weak browsing engagement."
        ),
        "ProductRelated_Duration": (
            "This histogram with KDE displays total time spent on product-related pages (`ProductRelated_Duration`), "
            "which is strongly right-skewed across both classes. Purchasing sessions display a heavier density "
            "at longer browsing durations compared to the sharp spike near zero seconds seen among non-purchasers. "
            "For our classifier, longer product exploration signals genuine shopping intent, though extreme "
            "duration outliers highlight the need for careful scaling in distance-based models like kNN."
        ),
        "Administrative_Duration": (
            "This histogram with KDE illustrates time spent on account and administrative pages "
            "(`Administrative_Duration`) across both `Revenue` classes. Most non-purchasing sessions spend "
            "zero seconds on administrative pages, while purchasing sessions more frequently show positive "
            "durations associated with logging in, managing carts, or reviewing account details. "
            "Although right-skewed, this pattern adds complementary signal to product browsing metrics when "
            "identifying shoppers progressing toward checkout."
        ),
    }

    col_v2, col_t2 = st.columns([2, 1])
    with col_v2:
        # Clip display range at 99th percentile ONLY for extreme duration tails so the KDE shape is clearly legible
        # while noting the clipping transparently in the title when applied.
        fig, ax = plt.subplots(figsize=(8, 4.6))
        if hist_feature in ("ProductRelated_Duration", "Administrative_Duration"):
            upper_q = float(plot_df[hist_feature].quantile(0.99))
            display_df = plot_df[plot_df[hist_feature] <= upper_q]
            title_suffix = f" (displayed up to 99th percentile: {upper_q:,.0f}s)"
        else:
            display_df = plot_df
            title_suffix = ""

        sns.histplot(
            data=display_df,
            x=hist_feature,
            hue="Revenue_Label",
            palette=class_palette,
            bins=40,
            kde=True,
            stat="density",
            common_norm=False,
            alpha=0.45,
            ax=ax,
        )
        ax.set_title(
            f"Distribution of {hist_feature} by Revenue{title_suffix}",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_xlabel(hist_feature)
        ax.set_ylabel("Density")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_t2:
        st.markdown("#### Chart Interpretation")
        st.markdown(hist_explanations[hist_feature])

    st.divider()

    # --- Chart 3: Scatter Plot (BounceRates vs ExitRates) ---
    st.subheader("3. Scatter Plot: BounceRates vs. ExitRates Colored by Revenue")
    col_v3, col_t3 = st.columns([2, 1])
    with col_v3:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        sns.scatterplot(
            data=plot_df,
            x="BounceRates",
            y="ExitRates",
            hue="Revenue_Label",
            palette=class_palette,
            alpha=0.55,
            s=28,
            edgecolor="none",
            ax=ax,
        )
        ax.set_title("BounceRates vs. ExitRates by Purchase Outcome", fontsize=12, fontweight="bold")
        ax.set_xlabel("BounceRates")
        ax.set_ylabel("ExitRates")
        ax.legend(title="Revenue")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_t3:
        corr_be = float(df["BounceRates"].corr(df["ExitRates"]))
        st.markdown("#### Chart Interpretation")
        st.markdown(
            f"This scatter plot examines the joint relationship between `BounceRates` and `ExitRates`, "
            f"colored by whether the session ended in a purchase. The two variables exhibit a very "
            f"strong positive linear relationship (`r = {corr_be:.2f}`) bounded below by the diagonal "
            f"`ExitRates ≥ BounceRates` (since every bounced session is also an exit), and purchasing "
            f"sessions concentrate tightly in the bottom-left corner where both rates are low. "
            f"For the classification problem, this confirms strong collinearity between the two features "
            f"and shows that low-bounce, low-exit browsing is a necessary characteristic of nearly all buyers."
        )


# ===========================================================================
# TAB 3: DATA PRE-PROCESSING
# ===========================================================================
with tab3:
    st.header("Data Pre-processing & Anti-Leakage Pipeline")

    # 1. Missing Value Check
    st.subheader("1. Missing Value Audit (`df.isnull().sum()`)")
    missing_series = df.isnull().sum()
    total_missing = int(missing_series.sum())
    missing_df = pd.DataFrame(
        {
            "Column": missing_series.index,
            "Missing Count": missing_series.values,
            "Missing (%)": (missing_series.values / len(df) * 100).round(2),
        }
    )

    col_m1, col_m2 = st.columns([1.2, 1.8])
    with col_m1:
        st.dataframe(missing_df, width="stretch", hide_index=True, height=340)
    with col_m2:
        st.markdown("#### Findings & Pipeline Imputation Strategy")
        st.success(
            f"Total missing values across all {df.shape[0]:,} rows and {df.shape[1]} columns: "
            f"**{total_missing}**."
        )
        st.markdown(
            """
            Even though the UCI Online Shoppers dataset has **zero missing entries**, production
            machine learning pipelines must still guard against incomplete or corrupted records at
            inference time. Therefore, our `scikit-learn` `ColumnTransformer` embeds imputation
            explicitly inside the training pipeline:

            - **Numeric pipeline:** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
              Median imputation is robust against the heavy right-skew and outliers present in duration
              features.
            - **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` followed by
              `OneHotEncoder(handle_unknown="ignore")`. Mode imputation fills missing categories cleanly,
              while `handle_unknown="ignore"` prevents runtime crashes if an unseen category appears in
              future production traffic.
            - **Anti-leakage guarantee:** All imputers, scalers, and encoders are fitted **exclusively on
              the 80% training split** (`X_train`) after stratified splitting.
            """
        )

    st.divider()

    # 2. Correlation Analysis
    st.subheader("2. Numeric Feature Correlation Analysis")
    corr_matrix = df[NUMERIC_FEATURES].corr()
    r_bounce_exit = float(corr_matrix.loc["BounceRates", "ExitRates"])
    r_prod_dur = float(corr_matrix.loc["ProductRelated", "ProductRelated_Duration"])
    r_admin_dur = float(corr_matrix.loc["Administrative", "Administrative_Duration"])
    r_info_dur = float(corr_matrix.loc["Informational", "Informational_Duration"])

    col_corr_plot, col_corr_text = st.columns([2, 1])
    with col_corr_plot:
        fig, ax = plt.subplots(figsize=(10, 7.5))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.4,
            annot_kws={"size": 8},
            ax=ax,
        )
        ax.set_title("Pearson Correlation Heatmap of 14 Numeric Predictors", fontsize=12, fontweight="bold")
        plt.xticks(rotation=45, ha="right", fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_corr_text:
        st.markdown("#### Key Strongly Correlated Pairs")
        st.markdown(
            f"""
            - **`BounceRates` & `ExitRates` (`r = {r_bounce_exit:.2f}`):** The strongest linear
              relationship in the dataset. Because a bounce is by definition a single-page exit,
              sessions with high bounce rates inevitably exhibit high exit rates.
            - **`ProductRelated` & `ProductRelated_Duration` (`r = {r_prod_dur:.2f}`):** Visiting more
              product pages naturally accumulates more browsing time, creating a strong positive
              correlation.
            - **`Informational` & `Informational_Duration` (`r = {r_info_dur:.2f}`)** and
              **`Administrative` & `Administrative_Duration` (`r = {r_admin_dur:.2f}`):** Moderate-to-strong
              positive correlations following the same page-count vs. time-spent pattern.
            - **Modeling implication:** Tree ensembles like **Random Forest** handle correlated
              predictors gracefully (though importance can be split across correlated pairs), while
              **kNN** benefits from standardization so correlated large-scale duration features do not
              overwhelm Euclidean distance calculations.
            """
        )

    st.divider()

    # 3. Before-and-After Transformation Preview
    st.subheader("3. Before-and-After Pre-processing Preview (Training Set Only)")
    st.markdown(
        "Below are the first 5 rows of `X_train` **before** transformation (raw values) and **after** "
        "passing through the training-fitted `ColumnTransformer` (standardized numeric features with "
        "mean ≈ 0, std ≈ 1 + one-hot encoded categorical columns)."
    )

    fitted_preprocessor = active_result["pipeline"].named_steps["preprocessor"]
    X_train_sample_raw = active_result["X_train"].head(5)
    X_train_sample_transformed = to_dense_array(
        fitted_preprocessor.transform(X_train_sample_raw)
    )
    transformed_cols = clean_feature_names(fitted_preprocessor.get_feature_names_out())
    X_train_sample_proc_df = pd.DataFrame(
        X_train_sample_transformed,
        columns=transformed_cols,
        index=X_train_sample_raw.index,
    ).round(3)

    st.markdown("**Before Pre-processing (Raw `X_train` — 17 columns):**")
    st.dataframe(X_train_sample_raw, width="stretch")

    st.markdown(
        f"**After Pre-processing (Standardized Numeric + One-Hot Encoded Categorical — "
        f"{X_train_sample_proc_df.shape[1]} columns):**"
    )
    st.dataframe(X_train_sample_proc_df, width="stretch")

    st.divider()

    # 4. Scale Check & Normalization Decision
    st.subheader("4. Scale Check & Normalization Decision")
    X_train_num = active_result["X_train"][NUMERIC_FEATURES]
    scale_df = pd.DataFrame(
        {
            "Feature": NUMERIC_FEATURES,
            "Train Min": X_train_num.min().values,
            "Train Max": X_train_num.max().values,
            "Range (Max − Min)": (X_train_num.max() - X_train_num.min()).values,
            "Train Mean": X_train_num.mean().values,
            "Train Std": X_train_num.std().values,
        }
    ).sort_values("Range (Max − Min)", ascending=False)

    col_scale_tbl, col_scale_txt = st.columns([1.4, 1.6])
    with col_scale_tbl:
        st.dataframe(scale_df.round(3), width="stretch", hide_index=True)

    with col_scale_txt:
        max_prod_dur = float(X_train_num["ProductRelated_Duration"].max())
        max_bounce = float(X_train_num["BounceRates"].max())
        st.markdown("#### Why `StandardScaler` Is Necessary")
        st.markdown(
            f"""
            The training set exhibits massive scale disparities spanning **five orders of magnitude**:
            - `ProductRelated_Duration` ranges from `0.0` up to **`{max_prod_dur:,.1f}` seconds**
              (~17.8 hours).
            - `BounceRates` and `ExitRates` are bounded between `0.0` and **`{max_bounce:.2f}`**.
            - `SpecialDay` lies strictly within `[0.0, 1.0]`.

            **Normalization Decision:**
            1. **Essential for k-Nearest Neighbors (kNN):** kNN computes Euclidean distances between
               sessions. Without scaling, a 100-second difference in `ProductRelated_Duration` would
               completely drown out a critical `0.15` difference in `ExitRates` or `BounceRates`.
               Applying `StandardScaler()` transforms every numeric feature to zero mean and unit
               variance so all features contribute proportionally to distance calculations.
            2. **Consistent & Fair Comparison with Random Forest:** Random Forest splits on feature
               thresholds and is mathematically invariant to monotonic feature scaling. Keeping
               `StandardScaler()` inside the shared, training-only `ColumnTransformer` guarantees an
               identical, leakage-free preprocessing pipeline for an apples-to-apples comparison
               between kNN and Random Forest.
            """
        )


# ===========================================================================
# TAB 4: FEATURE IMPORTANCE
# ===========================================================================
with tab4:
    st.header("Feature Importance Analysis")
    st.markdown(
        "To measure which session signals drive purchase predictions, a "
        "`RandomForestClassifier(n_estimators=100, random_state=42)` is fitted **strictly on the "
        "processed training set (`X_train`, `y_train`)**. Computing importances only on training data "
        "prevents any test-set information from leaking into feature analysis."
    )

    rf_pipeline = rf_result["pipeline"]
    rf_preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_classifier = rf_pipeline.named_steps["classifier"]

    feat_names = clean_feature_names(rf_preprocessor.get_feature_names_out())
    importances = rf_classifier.feature_importances_

    importance_df = (
        pd.DataFrame(
            {
                "Feature": feat_names,
                "Importance": importances,
                "Importance (%)": importances * 100.0,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.insert(0, "Rank", range(1, len(importance_df) + 1))

    top10_df = importance_df.head(10).copy()

    col_fi_chart, col_fi_table = st.columns([1.6, 1.4])
    with col_fi_chart:
        st.subheader("Top 10 Most Important Features")
        fig, ax = plt.subplots(figsize=(8, 5.2))
        sns.barplot(
            data=top10_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            palette="viridis",
            legend=False,
            ax=ax,
        )
        for idx, row in top10_df.iterrows():
            ax.text(
                row["Importance"] + 0.004,
                idx,
                f"{row['Importance']:.3f} ({row['Importance (%)']:.1f}%)",
                va="center",
                ha="left",
                fontsize=9,
            )
        ax.set_title(
            "Top 10 Features by Random Forest Impurity-Based Importance (Train Set)",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)")
        ax.set_ylabel("")
        ax.set_xlim(0, top10_df["Importance"].max() * 1.24)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_fi_table:
        st.subheader("All Ranked Features")
        st.dataframe(
            importance_df.assign(
                Importance=importance_df["Importance"].round(4),
                **{"Importance (%)": importance_df["Importance (%)"].round(2)},
            ),
            width="stretch",
            hide_index=True,
            height=420,
        )

    st.subheader("Interpretation & Connection to Tab 2 Visualizations")
    pv_imp = float(importance_df.loc[importance_df["Feature"] == "PageValues", "Importance (%)"].iloc[0])
    er_imp = float(importance_df.loc[importance_df["Feature"] == "ExitRates", "Importance (%)"].iloc[0])
    pd_imp = float(
        importance_df.loc[importance_df["Feature"] == "ProductRelated_Duration", "Importance (%)"].iloc[0]
    )
    st.markdown(
        f"""
        The Random Forest rankings align closely with our exploratory findings from **Tab 2**:

        - **`PageValues` ({pv_imp:.1f}% importance — Rank #1):** Dominates the model by a wide margin.
          This directly mirrors the **Tab 2 Box Plot**, where non-purchasing sessions sat tightly at
          `0.0` while purchasing sessions exhibited dramatically elevated page values—making
          `PageValues` the single cleanest splitting criterion in the forest.
        - **`ExitRates` ({er_imp:.1f}% importance):** Ranks near the top alongside `BounceRates`.
          In the **Tab 2 Scatter Plot** (`BounceRates` vs. `ExitRates`), purchasing sessions were
          concentrated almost exclusively in the low-exit, low-bounce corner, explaining why the tree
          ensemble relies heavily on `ExitRates` to rule out disengaged sessions.
        - **`ProductRelated_Duration` ({pd_imp:.1f}% importance) & `ProductRelated`:** Both capture
          depth of shopping engagement. As seen in the **Tab 2 Interactive Histogram**, buyers tend to
          spend longer actively inspecting product pages than casual visitors who leave after brief visits.
        - **Seasonal & Behavioral Context (`Month_Nov`, `Administrative_Duration`, `BounceRates`):**
          Seasonal peaks such as November (Black Friday / pre-holiday shopping) and administrative/cart
          interaction durations provide secondary lift once primary value and exit signals are accounted for.
        """
    )


# ===========================================================================
# TAB 5: CLASSIFICATION MODEL
# ===========================================================================
with tab5:
    st.header(f"Classification Model: {selected_model}")

    # Side-by-side Performance & Sample Counts
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test Accuracy", f"{active_result['accuracy']:.2%}")
    m2.metric("Test Error Rate", f"{active_result['error_rate']:.2%}")
    m3.metric("Total Samples", f"{len(df):,}")
    m4.metric("Training Set (80%)", f"{len(active_result['X_train']):,}")
    m5.metric("Test Set (20%)", f"{len(active_result['X_test']):,}")

    st.divider()

    col_model_info, col_workflow = st.columns(2)
    with col_model_info:
        st.subheader("Active Model Explanation")
        if selected_model == "Random Forest Classifier":
            st.markdown(
                """
                **Random Forest Classifier (`n_estimators=100, random_state=42`)**

                - **How it works:** Builds an ensemble of 100 independent decision trees trained on
                  bootstrap samples of the training data, selecting random feature subsets at each
                  split and aggregating predictions by majority vote.
                - **Why it fits this problem:** E-commerce purchasing behavior involves non-linear
                  thresholds (e.g., `PageValues > 0` combined with low `ExitRates` and active product
                  browsing) and mixed numeric/categorical signals. Random Forest captures these
                  non-linear interactions naturally, resists overfitting compared to a single tree,
                  and handles correlated features (`BounceRates` & `ExitRates`) robustly.
                """
            )
        else:
            st.markdown(
                """
                **k-Nearest Neighbors Classifier (`n_neighbors=7`)**

                - **How it works:** A non-parametric, instance-based classifier that predicts a session's
                  purchase outcome using the majority label among its `k = 7` closest sessions in the
                  standardized feature space (using Euclidean distance).
                - **Why it fits this problem & trade-offs:** kNN provides an intuitive local-similarity
                  baseline ("do sessions with similar browsing metrics usually convert?"). Because
                  distance metrics are sensitive to feature magnitude and high dimensionality after
                  one-hot encoding, scaling via `StandardScaler` inside the pipeline is essential,
                  though kNN generally underperforms tree ensembles on sharp threshold boundaries like
                  `PageValues`.
                """
            )

    with col_workflow:
        st.subheader("Leakage-Free Train/Test Pipeline Workflow")
        st.markdown(
            """
            1. **Raw Dataset Preparation:** Load 12,330 sessions (14 numeric + 3 categorical predictors)
               and convert target `Revenue` to integer `0` / `1`.
            2. **Stratified 80/20 Split (`random_state=42`, `stratify=y`):** Split into `9,864` training
               sessions and `2,466` untouched test sessions **before** any imputation, scaling, or
               encoding.
            3. **`ColumnTransformer` Inside `Pipeline`:**
               - Numeric branch: `SimpleImputer(strategy="median")` → `StandardScaler()`
               - Categorical branch: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
            4. **Training & Evaluation:** Fit the entire pipeline exclusively on `(X_train, y_train)`
               and evaluate once on `(X_test, y_test)` to compute unbiased **Test Accuracy** and
               **Test Error Rate (`1 - accuracy`)**.
            """
        )

    st.divider()

    # Confusion Matrix & Model Comparison
    col_cm, col_cmp = st.columns([1.2, 1.3])
    with col_cm:
        st.subheader(f"Confusion Matrix — {selected_model}")
        cm = active_result["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: No Purchase (0)", "Pred: Purchase (1)"],
            yticklabels=["Actual: No Purchase (0)", "Actual: Purchase (1)"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title("Test Set Confusion Matrix", fontsize=11.5, fontweight="bold")
        ax.set_ylabel("True Class")
        ax.set_xlabel("Predicted Class")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_cmp:
        st.subheader("Model Comparison (Same 80/20 Test Split)")
        comparison_df = pd.DataFrame(
            {
                "Model": ["Random Forest Classifier", "k-Nearest Neighbors (kNN)"],
                "Key Hyperparameters": [
                    "n_estimators=100, random_state=42",
                    "n_neighbors=7",
                ],
                "Test Accuracy": [
                    f"{rf_result['accuracy']:.2%}",
                    f"{knn_result['accuracy']:.2%}",
                ],
                "Test Error Rate": [
                    f"{rf_result['error_rate']:.2%}",
                    f"{knn_result['error_rate']:.2%}",
                ],
                "Active": [
                    "Selected" if selected_model == "Random Forest Classifier" else "",
                    "Selected" if selected_model == "k-Nearest Neighbors (kNN)" else "",
                ],
            }
        )
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        st.markdown("**Active Model Per-Class Metrics (Test Set)**")
        rep = active_result["classification_report"]
        rep_df = pd.DataFrame(
            {
                "Class": ["No Purchase (0)", "Purchase (1)"],
                "Precision": [
                    round(rep["No Purchase (0)"]["precision"], 3),
                    round(rep["Purchase (1)"]["precision"], 3),
                ],
                "Recall": [
                    round(rep["No Purchase (0)"]["recall"], 3),
                    round(rep["Purchase (1)"]["recall"], 3),
                ],
                "F1-Score": [
                    round(rep["No Purchase (0)"]["f1-score"], 3),
                    round(rep["Purchase (1)"]["f1-score"], 3),
                ],
                "Support": [
                    int(rep["No Purchase (0)"]["support"]),
                    int(rep["Purchase (1)"]["support"]),
                ],
            }
        )
        st.dataframe(rep_df, width="stretch", hide_index=True)


# ===========================================================================
# TAB 6: MAKE A PREDICTION
# ===========================================================================
with tab6:
    st.header("Make a Live Session Prediction")
    st.markdown(
        f"Enter a shopper's session metrics below and submit to pass the raw inputs directly "
        f"through the trained **{selected_model}** `Pipeline` (imputation, scaling, one-hot encoding, "
        f"and classification happen automatically inside the pipeline)."
    )

    month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    available_months = [m for m in month_order if m in df["Month"].unique()] + [
        m for m in sorted(df["Month"].dropna().unique()) if m not in month_order
    ]
    visitor_options = sorted(df["VisitorType"].dropna().unique().tolist())

    os_options = sorted(int(v) for v in df["OperatingSystems"].dropna().unique())
    browser_options = sorted(int(v) for v in df["Browser"].dropna().unique())
    region_options = sorted(int(v) for v in df["Region"].dropna().unique())
    traffic_options = sorted(int(v) for v in df["TrafficType"].dropna().unique())

    default_os = int(df["OperatingSystems"].mode().iloc[0])
    default_browser = int(df["Browser"].mode().iloc[0])
    default_region = int(df["Region"].mode().iloc[0])
    default_traffic = int(df["TrafficType"].mode().iloc[0])

    with st.form("prediction_form"):
        st.subheader("1. Core Value & Engagement Metrics")
        f1, f2, f3, f4 = st.columns(4)
        page_values = f1.number_input(
            "PageValues",
            min_value=0.0,
            max_value=400.0,
            value=15.0,
            step=1.0,
            help="Average page value assigned prior to transaction (0 to ~362 in dataset).",
        )
        exit_rates = f2.number_input(
            "ExitRates",
            min_value=0.0,
            max_value=0.20,
            value=0.02,
            step=0.005,
            format="%.4f",
            help="Average exit rate of visited pages (0.00 to 0.20).",
        )
        bounce_rates = f3.number_input(
            "BounceRates",
            min_value=0.0,
            max_value=0.20,
            value=0.005,
            step=0.005,
            format="%.4f",
            help="Average bounce rate of visited pages (0.00 to 0.20).",
        )
        special_day = f4.slider(
            "SpecialDay",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.2,
            help="Proximity to a special holiday (0.0 = normal day, 1.0 = special day).",
        )

        st.subheader("2. Page Counts & Browsing Durations (Seconds)")
        p1, p2, p3 = st.columns(3)
        administrative = p1.number_input(
            "Administrative (Pages)",
            min_value=0,
            max_value=30,
            value=2,
            step=1,
        )
        administrative_duration = p1.number_input(
            "Administrative_Duration (s)",
            min_value=0.0,
            max_value=3500.0,
            value=60.0,
            step=10.0,
        )

        informational = p2.number_input(
            "Informational (Pages)",
            min_value=0,
            max_value=25,
            value=0,
            step=1,
        )
        informational_duration = p2.number_input(
            "Informational_Duration (s)",
            min_value=0.0,
            max_value=2600.0,
            value=0.0,
            step=10.0,
        )

        product_related = p3.number_input(
            "ProductRelated (Pages)",
            min_value=0,
            max_value=750,
            value=25,
            step=1,
        )
        product_related_duration = p3.number_input(
            "ProductRelated_Duration (s)",
            min_value=0.0,
            max_value=65000.0,
            value=900.0,
            step=50.0,
        )

        st.subheader("3. Session Timing, Visitor Profile & Technical Context")
        c_ctx1, c_ctx2, c_ctx3 = st.columns(3)
        month_val = c_ctx1.selectbox(
            "Month",
            options=available_months,
            index=available_months.index("Nov") if "Nov" in available_months else 0,
        )
        visitor_type_val = c_ctx2.selectbox(
            "VisitorType",
            options=visitor_options,
            index=(
                visitor_options.index("Returning_Visitor")
                if "Returning_Visitor" in visitor_options
                else 0
            ),
        )
        weekend_bool = c_ctx3.selectbox(
            "Weekend",
            options=[False, True],
            format_func=lambda v: "Yes (Weekend)" if v else "No (Weekday)",
            index=0,
        )

        t1, t2, t3, t4 = st.columns(4)
        os_val = t1.selectbox(
            "OperatingSystems",
            options=os_options,
            index=os_options.index(default_os),
        )
        browser_val = t2.selectbox(
            "Browser",
            options=browser_options,
            index=browser_options.index(default_browser),
        )
        region_val = t3.selectbox(
            "Region",
            options=region_options,
            index=region_options.index(default_region),
        )
        traffic_val = t4.selectbox(
            "TrafficType",
            options=traffic_options,
            index=traffic_options.index(default_traffic),
        )

        submitted = st.form_submit_button(
            "Predict Purchasing Intention",
            type="primary",
            width="stretch",
        )

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "Administrative": int(administrative),
                    "Administrative_Duration": float(administrative_duration),
                    "Informational": int(informational),
                    "Informational_Duration": float(informational_duration),
                    "ProductRelated": int(product_related),
                    "ProductRelated_Duration": float(product_related_duration),
                    "BounceRates": float(bounce_rates),
                    "ExitRates": float(exit_rates),
                    "PageValues": float(page_values),
                    "SpecialDay": float(special_day),
                    "OperatingSystems": int(os_val),
                    "Browser": int(browser_val),
                    "Region": int(region_val),
                    "TrafficType": int(traffic_val),
                    "Month": str(month_val),
                    "VisitorType": str(visitor_type_val),
                    "Weekend": "True" if weekend_bool else "False",
                }
            ]
        )[ALL_FEATURES]

        for col in CATEGORICAL_FEATURES:
            input_df[col] = input_df[col].astype("object")

        active_pipeline = active_result["pipeline"]
        pred_class = int(active_pipeline.predict(input_df)[0])
        pred_proba = active_pipeline.predict_proba(input_df)[0]
        prob_no = float(pred_proba[0])
        prob_yes = float(pred_proba[1])

        st.divider()
        res_col, perf_col = st.columns([3, 2])

        with res_col:
            st.subheader("Prediction Result")
            if pred_class == 1:
                st.success("### Predicted Outcome: WILL PURCHASE (Revenue = 1)")
            else:
                st.warning("### Predicted Outcome: WILL NOT PURCHASE (Revenue = 0)")

            p_col1, p_col2 = st.columns(2)
            p_col1.metric("Probability: WILL PURCHASE (1)", f"{prob_yes:.2%}")
            p_col2.metric("Probability: WILL NOT PURCHASE (0)", f"{prob_no:.2%}")

            st.caption("Estimated Purchase Probability")
            st.progress(min(max(prob_yes, 0.0), 1.0))

        with perf_col:
            st.subheader("Model Reliability Context")
            st.markdown(f"**Active Model:** `{selected_model}`")
            acc_col, err_col = st.columns(2)
            acc_col.metric(
                "Model Test Accuracy",
                f"{active_result['accuracy']:.2%}",
            )
            err_col.metric(
                "Model Test Error Rate",
                f"{active_result['error_rate']:.2%}",
            )
            st.caption(
                "Evaluated on the stratified 20% test set "
                f"({len(active_result['X_test']):,} unseen sessions)."
            )
