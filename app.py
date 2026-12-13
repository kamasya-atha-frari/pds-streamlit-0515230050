# Online Shoppers Purchasing Intention - Streamlit App
# Programming for Data Science Term Project (UCI Dataset ID: 468)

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

st.set_page_config(
    page_title="Online Shoppers Purchasing Intention",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid")

DATASET_URL = (
    "https://archive.ics.uci.edu/dataset/468/"
    "online+shoppers+purchasing+intention+dataset"
)

NUM_COLS = [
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

CAT_COLS = ["Month", "VisitorType", "Weekend"]
FEATURE_COLS = NUM_COLS + CAT_COLS
TARGET_COL = "Revenue"

MODEL_CHOICES = [
    "Random Forest Classifier",
    "k-Nearest Neighbors (kNN)",
]

COLUMN_NOTES = {
    "Administrative": "Number of administrative pages (like account settings) visited.",
    "Administrative_Duration": "Total time in seconds spent on administrative pages.",
    "Informational": "Number of informational pages (FAQ, shipping, about us) visited.",
    "Informational_Duration": "Total time in seconds spent on informational pages.",
    "ProductRelated": "Number of product pages viewed in the session.",
    "ProductRelated_Duration": "Total time in seconds spent on product pages.",
    "BounceRates": "Average bounce rate of visited pages (visitors leaving after one page).",
    "ExitRates": "Average exit rate of visited pages (share of sessions ending on that page).",
    "PageValues": "Average value assigned to pages visited before a transaction.",
    "SpecialDay": "How close the visit date is to a holiday like Valentine's Day or Mother's Day (0 to 1).",
    "OperatingSystems": "Code for the visitor's operating system.",
    "Browser": "Code for the visitor's browser.",
    "Region": "Code for the visitor's geographic region.",
    "TrafficType": "Code for the traffic source (e.g., direct, banner ad, SMS).",
    "Month": "Month when the session took place.",
    "VisitorType": "Whether the user is a Returning_Visitor, New_Visitor, or Other.",
    "Weekend": "Whether the visit happened on a weekend (True/False).",
    "Revenue": "Target variable: 1 if the session ended with a purchase, 0 if not.",
}


@st.cache_data(show_spinner="Loading dataset from UCI repository...")
def load_data():
    dataset = fetch_ucirepo(id=468)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()

    # Convert Revenue to integer 0/1
    y_raw = targets[TARGET_COL] if TARGET_COL in targets.columns else targets.iloc[:, 0]
    if pd.api.types.is_bool_dtype(y_raw) or pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.astype(int)
    else:
        y = (
            y_raw.astype(str)
            .str.strip()
            .str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0})
            .astype(int)
        )

    df = features[FEATURE_COLS].copy()

    # Convert Weekend booleans to strings so the categorical imputer/encoder handles them cleanly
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

    for col in CAT_COLS:
        df[col] = df[col].astype("object")

    df[TARGET_COL] = y.values
    return df


def make_preprocessor():
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ],
        remainder="drop",
    )


@st.cache_resource(show_spinner="Training model...")
def train_model(model_name):
    df = load_data()
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # Split 80/20 before scaling or encoding to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    if model_name == "Random Forest Classifier":
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        clf = KNeighborsClassifier(n_neighbors=7)

    pipe = Pipeline(
        [
            ("preprocessor", make_preprocessor()),
            ("classifier", clf),
        ]
    )

    # Fit preprocessing and classifier only on the training data
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    err = 1.0 - acc
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Purchase (0)", "Purchase (1)"],
        output_dict=True,
    )

    return {
        "model_name": model_name,
        "pipeline": pipe,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": acc,
        "error_rate": err,
        "cm": cm,
        "report": report,
    }


def strip_prefixes(names):
    # Remove ColumnTransformer prefixes ('num__', 'cat__') for cleaner chart/table labels
    return [n.split("__", 1)[1] if "__" in n else str(n) for n in names]


def as_dense(arr):
    return arr.toarray() if hasattr(arr, "toarray") else np.asarray(arr)


df = load_data()

# Sidebar: model selector and test set metrics
with st.sidebar:
    st.title("Model Controls")
    st.caption("Online Shoppers Dataset (UCI ID: 468)")

    selected_model = st.radio(
        "Choose a model",
        options=MODEL_CHOICES,
        index=0,
    )

    active_res = train_model(selected_model)
    rf_res = (
        active_res
        if selected_model == "Random Forest Classifier"
        else train_model("Random Forest Classifier")
    )
    knn_res = (
        active_res
        if selected_model == "k-Nearest Neighbors (kNN)"
        else train_model("k-Nearest Neighbors (kNN)")
    )

    st.divider()
    st.subheader("Test Set Results")
    st.metric("Test Accuracy", f"{active_res['accuracy']:.2%}")
    st.metric("Test Error Rate (1 - Accuracy)", f"{active_res['error_rate']:.2%}")

    st.divider()
    st.markdown(
        f"""
        **Setup Summary**
        - Train / Test: {len(active_res['X_train']):,} / {len(active_res['X_test']):,} (80/20 stratified)
        - Features: {len(NUM_COLS)} numeric, {len(CAT_COLS)} categorical
        - Random state: `42`
        """
    )

st.title("Online Shoppers Purchasing Intention")
st.markdown(
    "Predicting whether an e-commerce session ends in a purchase using the "
    f"[UCI Online Shoppers Purchasing Intention Dataset (ID: 468)]({DATASET_URL})."
)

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

# --- Tab 1: Data Overview ---
with tab1:
    st.header("Data Overview")

    st.markdown(
        f"""
        - **Dataset:** Online Shoppers Purchasing Intention Dataset (UCI ID: `468`)
        - **Source:** [UCI Machine Learning Repository]({DATASET_URL})
        - **What each row represents:** Each of the **{df.shape[0]:,} rows** is one browsing
          session from a different user collected over a 1-year period. Keeping one session per
          user avoids biasing the data toward a single promotion, holiday, or repeat buyer.
        """
    )

    st.subheader("Why This Problem Matters")
    st.info(
        "Most visitors browse an online store and leave without buying anything. If a retailer "
        "can spot which sessions are likely to convert (or drop off), they can show better "
        "recommendations, offer timely discounts to reduce cart abandonment, and spend marketing "
        "budgets more effectively."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (Sessions)", f"{df.shape[0]:,}")
    c2.metric("Total Columns", f"{df.shape[1]}")
    c3.metric("Numeric Features", f"{len(NUM_COLS)}")
    c4.metric("Categorical Features", f"{len(CAT_COLS)}")

    st.subheader("Sample Data")
    st.dataframe(df.head(15), width="stretch")

    col_types, col_defs = st.columns([1, 2])
    with col_types:
        st.subheader("Data Types")
        dtype_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Role": [
                    "Target (0/1)"
                    if c == TARGET_COL
                    else ("Numeric" if c in NUM_COLS else "Categorical")
                    for c in df.columns
                ],
                "Dtype": [str(df[c].dtype) for c in df.columns],
                "Unique": [df[c].nunique() for c in df.columns],
            }
        )
        st.dataframe(dtype_df, width="stretch", hide_index=True)

    with col_defs:
        st.subheader("Column Descriptions")
        defs_df = pd.DataFrame(
            {
                "Column": list(COLUMN_NOTES.keys()),
                "Type": [
                    "Target"
                    if k == TARGET_COL
                    else ("Numeric" if k in NUM_COLS else "Categorical")
                    for k in COLUMN_NOTES
                ],
                "Meaning": list(COLUMN_NOTES.values()),
            }
        )
        st.dataframe(defs_df, width="stretch", hide_index=True)

    st.subheader("Summary Statistics (`describe()`)")
    st.markdown("**Numeric Columns**")
    st.dataframe(df[NUM_COLS].describe().T.round(3), width="stretch")

    st.markdown("**Categorical Columns**")
    st.dataframe(df[CAT_COLS].describe().T, width="stretch")

    st.subheader("Target Class Distribution (`Revenue`)")
    counts = df[TARGET_COL].value_counts().sort_index()
    pcts = df[TARGET_COL].value_counts(normalize=True).sort_index() * 100
    dist_df = pd.DataFrame(
        {
            "Revenue": ["0 - No Purchase", "1 - Purchase"],
            "Sessions": [int(counts.get(0, 0)), int(counts.get(1, 0))],
            "Percentage (%)": [
                round(float(pcts.get(0, 0.0)), 2),
                round(float(pcts.get(1, 0.0)), 2),
            ],
        }
    )

    col_tbl, col_bar = st.columns([1, 2])
    with col_tbl:
        st.dataframe(dist_df, width="stretch", hide_index=True)
        st.markdown(
            f"Only **{dist_df.loc[1, 'Percentage (%)']:.2f}%** of sessions ended in a purchase "
            f"({dist_df.loc[1, 'Sessions']:,} out of {len(df):,}). Since the classes are imbalanced, "
            "we use a stratified train-test split so both splits keep the same buy/no-buy ratio."
        )

    with col_bar:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.barplot(
            data=dist_df,
            x="Revenue",
            y="Sessions",
            hue="Revenue",
            palette=["#4C72B0", "#55A868"],
            legend=False,
            ax=ax,
        )
        for i, row in dist_df.iterrows():
            ax.text(
                i,
                row["Sessions"] + 180,
                f"{row['Sessions']:,} ({row['Percentage (%)']:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_title("Revenue Class Counts", fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Number of Sessions")
        ax.set_ylim(0, dist_df["Sessions"].max() * 1.15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# --- Tab 2: Data Visualization ---
with tab2:
    st.header("Data Visualization")
    st.markdown(
        "These charts compare key browsing metrics between sessions that ended in a purchase "
        "(`Revenue = 1`) and those that did not (`Revenue = 0`)."
    )

    plot_df = df.copy()
    plot_df["Revenue_Label"] = plot_df[TARGET_COL].map(
        {0: "No Purchase (0)", 1: "Purchase (1)"}
    )
    palette_map = {"No Purchase (0)": "#4C72B0", "Purchase (1)": "#DD8452"}

    # 1. Box Plot
    st.subheader("1. PageValues by Revenue")
    col_c1, col_e1 = st.columns([2, 1])
    with col_c1:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        sns.boxplot(
            data=plot_df,
            x="Revenue_Label",
            y="PageValues",
            hue="Revenue_Label",
            palette=palette_map,
            legend=False,
            width=0.5,
            fliersize=3,
            ax=ax,
        )
        ax.set_title("PageValues by Purchase Outcome", fontsize=12, fontweight="bold")
        ax.set_xlabel("Revenue")
        ax.set_ylabel("PageValues")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_e1:
        med_no = df.loc[df[TARGET_COL] == 0, "PageValues"].median()
        med_yes = df.loc[df[TARGET_COL] == 1, "PageValues"].median()
        mean_yes = df.loc[df[TARGET_COL] == 1, "PageValues"].mean()
        st.markdown(
            f"This box plot compares `PageValues` across non-purchasing and purchasing sessions. "
            f"Non-buyers sit almost flat at zero (median `{med_no:.2f}`), while buyers reach much "
            f"higher values (median `{med_yes:.2f}`, mean `{mean_yes:.2f}`) with a wide spread. "
            f"Because the two boxes separate so clearly, `PageValues` is a very useful signal for "
            f"predicting `Revenue`."
        )

    st.divider()

    # 2. Interactive Histogram with KDE
    st.subheader("2. Session Metric Distribution (Histogram + KDE)")
    hist_col = st.selectbox(
        "Pick a feature to plot:",
        options=[
            "BounceRates",
            "ExitRates",
            "ProductRelated_Duration",
            "Administrative_Duration",
        ],
        index=0,
    )

    hist_notes = {
        "BounceRates": (
            "This histogram compares `BounceRates` for buyers and non-buyers. Purchasing sessions "
            "pile up right near `0.00`, while non-purchasing sessions stretch out to `0.20` where "
            "visitors leave after viewing just one page. A higher bounce rate is a clear sign that "
            "a session is unlikely to end in a purchase."
        ),
        "ExitRates": (
            "This histogram shows how `ExitRates` differ by purchase outcome. Buyers stay grouped "
            "at low exit rates (mostly below `0.04`), whereas non-buyers spread across much higher "
            "values up to `0.20`. That gap makes `ExitRates` helpful for spotting shoppers who stay "
            "engaged versus visitors who leave quickly."
        ),
        "ProductRelated_Duration": (
            "This histogram displays total time spent on product pages, capped at the 99th percentile "
            "so extreme outliers do not squash the plot. Non-purchasers spike heavily near zero seconds, "
            "while purchasers tend to spend more time browsing products. Longer product browsing points "
            "to stronger buying intent, and the wide range also shows why scaling matters for kNN."
        ),
        "Administrative_Duration": (
            "This histogram compares time spent on administrative pages (such as login or account "
            "screens) between the two groups. Most non-purchasers spend zero seconds on these pages, "
            "while purchasers more often record positive durations as they move toward checkout. "
            "Even though both groups are right-skewed, this adds extra context alongside product browsing."
        ),
    }

    col_c2, col_e2 = st.columns([2, 1])
    with col_c2:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        if hist_col in ("ProductRelated_Duration", "Administrative_Duration"):
            cap = float(plot_df[hist_col].quantile(0.99))
            sub_df = plot_df[plot_df[hist_col] <= cap]
            suffix = f" (up to 99th percentile: {cap:,.0f}s)"
        else:
            sub_df = plot_df
            suffix = ""

        sns.histplot(
            data=sub_df,
            x=hist_col,
            hue="Revenue_Label",
            palette=palette_map,
            bins=40,
            kde=True,
            stat="density",
            common_norm=False,
            alpha=0.45,
            ax=ax,
        )
        ax.set_title(f"{hist_col} Distribution by Revenue{suffix}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel(hist_col)
        ax.set_ylabel("Density")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_e2:
        st.markdown(hist_notes[hist_col])

    st.divider()

    # 3. Scatter Plot
    st.subheader("3. BounceRates vs. ExitRates")
    col_c3, col_e3 = st.columns([2, 1])
    with col_c3:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        sns.scatterplot(
            data=plot_df,
            x="BounceRates",
            y="ExitRates",
            hue="Revenue_Label",
            palette=palette_map,
            alpha=0.55,
            s=28,
            edgecolor="none",
            ax=ax,
        )
        ax.set_title("BounceRates vs. ExitRates by Revenue", fontsize=12, fontweight="bold")
        ax.set_xlabel("BounceRates")
        ax.set_ylabel("ExitRates")
        ax.legend(title="Revenue")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_e3:
        corr_be = float(df["BounceRates"].corr(df["ExitRates"]))
        st.markdown(
            f"This scatter plot shows `BounceRates` against `ExitRates`, colored by `Revenue`. "
            f"The two features follow a tight upward line (`r = {corr_be:.2f}`) with `ExitRates` "
            f"always at or above `BounceRates`, and almost every purchase sits in the bottom-left "
            f"corner where both rates are low. This tells us the two metrics carry overlapping "
            f"information and that buyers rarely bounce or exit early."
        )


# --- Tab 3: Data Pre-processing ---
with tab3:
    st.header("Data Pre-processing")

    # 1. Missing values
    st.subheader("1. Missing Value Check")
    missing = df.isnull().sum()
    missing_df = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing Count": missing.values,
            "Missing (%)": (missing.values / len(df) * 100).round(2),
        }
    )

    col_m1, col_m2 = st.columns([1.2, 1.8])
    with col_m1:
        st.dataframe(missing_df, width="stretch", hide_index=True, height=340)
    with col_m2:
        st.success(f"Total missing values found: **{int(missing.sum())}**")
        st.markdown(
            """
            `df.isnull().sum()` shows there are no missing values in this UCI dataset.
            Even so, we keep imputation inside the `ColumnTransformer` so the pipeline will not
            break if new prediction inputs ever have blank fields:

            - **Numeric columns:** `SimpleImputer(strategy="median")` + `StandardScaler()`.
              Median is safer than the mean here because duration columns are heavily skewed.
            - **Categorical columns:** `SimpleImputer(strategy="most_frequent")` +
              `OneHotEncoder(handle_unknown="ignore")`.
            - **No data leakage:** All preprocessing steps are fit **only on `X_train`** after
              the stratified 80/20 split.
            """
        )

    st.divider()

    # 2. Correlation analysis
    st.subheader("2. Correlation Heatmap (Numeric Features)")
    corr = df[NUM_COLS].corr()
    r_be = float(corr.loc["BounceRates", "ExitRates"])
    r_pr = float(corr.loc["ProductRelated", "ProductRelated_Duration"])
    r_ad = float(corr.loc["Administrative", "Administrative_Duration"])
    r_in = float(corr.loc["Informational", "Informational_Duration"])

    col_hm, col_hm_txt = st.columns([2, 1])
    with col_hm:
        fig, ax = plt.subplots(figsize=(10, 7.5))
        sns.heatmap(
            corr,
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
        ax.set_title("Correlation Matrix of Numeric Features", fontsize=12, fontweight="bold")
        plt.xticks(rotation=45, ha="right", fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_hm_txt:
        st.markdown("#### Strongest Pairs")
        st.markdown(
            f"""
            - **`BounceRates` & `ExitRates` (`r = {r_be:.2f}`):** Very high positive correlation
              because every bounce is also an exit from the site.
            - **`ProductRelated` & `ProductRelated_Duration` (`r = {r_pr:.2f}`):** Users who open
              more product pages naturally spend more time on them.
            - **`Informational` & `Informational_Duration` (`r = {r_in:.2f}`)** and
              **`Administrative` & `Administrative_Duration` (`r = {r_ad:.2f}`):** Same pattern of
              page count moving together with time spent.

            Random Forest handles correlated features well on its own, while kNN relies on scaling
            so large duration numbers do not dominate distance calculations.
            """
        )

    st.divider()

    # 3. Before and after preview
    st.subheader("3. Before vs. After Pre-processing (Training Data)")
    st.markdown(
        "Here are the first 5 rows of `X_train` before transformation and after passing through "
        "the training-only `ColumnTransformer` (scaled numeric columns + one-hot encoded categories)."
    )

    prep = active_res["pipeline"].named_steps["preprocessor"]
    raw_sample = active_res["X_train"].head(5)
    proc_sample = as_dense(prep.transform(raw_sample))
    proc_cols = strip_prefixes(prep.get_feature_names_out())
    proc_df = pd.DataFrame(proc_sample, columns=proc_cols, index=raw_sample.index).round(3)

    st.markdown("**Before (Raw `X_train`, 17 columns):**")
    st.dataframe(raw_sample, width="stretch")

    st.markdown(f"**After (Standardized & One-Hot Encoded, {proc_df.shape[1]} columns):**")
    st.dataframe(proc_df, width="stretch")

    st.divider()

    # 4. Scale check & normalization decision
    st.subheader("4. Feature Scale Check & Why We Standardize")
    X_tr_num = active_res["X_train"][NUM_COLS]
    scale_df = pd.DataFrame(
        {
            "Feature": NUM_COLS,
            "Train Min": X_tr_num.min().values,
            "Train Max": X_tr_num.max().values,
            "Range": (X_tr_num.max() - X_tr_num.min()).values,
            "Mean": X_tr_num.mean().values,
            "Std Dev": X_tr_num.std().values,
        }
    ).sort_values("Range", ascending=False)

    col_sc1, col_sc2 = st.columns([1.4, 1.6])
    with col_sc1:
        st.dataframe(scale_df.round(3), width="stretch", hide_index=True)

    with col_sc2:
        max_dur = float(X_tr_num["ProductRelated_Duration"].max())
        max_br = float(X_tr_num["BounceRates"].max())
        st.markdown(
            f"""
            The numeric columns sit on very different scales in the training set:
            - `ProductRelated_Duration` goes from `0` up to **`{max_dur:,.1f}` seconds**.
            - `BounceRates` and `ExitRates` only go from `0.0` to **`{max_br:.2f}`**.
            - `SpecialDay` stays between `0.0` and `1.0`.

            **Why we use `StandardScaler`:**
            1. **Needed for kNN:** kNN measures Euclidean distance between rows. Without scaling,
               `ProductRelated_Duration` would completely overpower small-range columns like
               `BounceRates` and `ExitRates`.
            2. **Fair comparison with Random Forest:** Random Forest splits on thresholds, so
               scaling does not change its splits. Keeping `StandardScaler` inside the training-only
               `Pipeline` keeps both models on the exact same setup without any test-set leakage.
            """
        )


# --- Tab 4: Feature Importance ---
with tab4:
    st.header("Feature Importance")
    st.markdown(
        "Feature importances below come from `RandomForestClassifier(n_estimators=100, random_state=42)` "
        "fit **only on the processed training set** so test data never influences the rankings."
    )

    rf_pipe = rf_res["pipeline"]
    rf_prep = rf_pipe.named_steps["preprocessor"]
    rf_clf = rf_pipe.named_steps["classifier"]

    feat_names = strip_prefixes(rf_prep.get_feature_names_out())
    imps = rf_clf.feature_importances_

    imp_df = (
        pd.DataFrame(
            {
                "Feature": feat_names,
                "Importance": imps,
                "Importance (%)": imps * 100.0,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.insert(0, "Rank", range(1, len(imp_df) + 1))
    top10 = imp_df.head(10).copy()

    col_fi1, col_fi2 = st.columns([1.6, 1.4])
    with col_fi1:
        st.subheader("Top 10 Features")
        fig, ax = plt.subplots(figsize=(8, 5.2))
        sns.barplot(
            data=top10,
            x="Importance",
            y="Feature",
            hue="Feature",
            palette="viridis",
            legend=False,
            ax=ax,
        )
        for i, row in top10.iterrows():
            ax.text(
                row["Importance"] + 0.004,
                i,
                f"{row['Importance']:.3f} ({row['Importance (%)']:.1f}%)",
                va="center",
                ha="left",
                fontsize=9,
            )
        ax.set_title("Top 10 Random Forest Feature Importances (Train Set)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Importance")
        ax.set_ylabel("")
        ax.set_xlim(0, top10["Importance"].max() * 1.24)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_fi2:
        st.subheader("Full Ranked Table")
        st.dataframe(
            imp_df.assign(
                Importance=imp_df["Importance"].round(4),
                **{"Importance (%)": imp_df["Importance (%)"].round(2)},
            ),
            width="stretch",
            hide_index=True,
            height=420,
        )

    pv_pct = float(imp_df.loc[imp_df["Feature"] == "PageValues", "Importance (%)"].iloc[0])
    er_pct = float(imp_df.loc[imp_df["Feature"] == "ExitRates", "Importance (%)"].iloc[0])
    pd_pct = float(
        imp_df.loc[imp_df["Feature"] == "ProductRelated_Duration", "Importance (%)"].iloc[0]
    )

    st.subheader("How This Connects to Tab 2")
    st.markdown(
        f"""
        The model rankings match what we saw visually in **Tab 2**:

        - **`PageValues` ({pv_pct:.1f}%, #1):** Far ahead of every other feature. This makes sense
          given the Tab 2 box plot, where non-buyers sat near `0` and buyers had much higher page values.
        - **`ExitRates` ({er_pct:.1f}%):** One of the next strongest predictors. In the Tab 2
          scatter plot and histogram, buyers stayed clustered at very low exit rates while non-buyers
          spread much higher.
        - **`ProductRelated_Duration` ({pd_pct:.1f}%) & `ProductRelated`:** Both measure how long
          and how deeply a visitor browses products, matching the heavier right tail for buyers in
          the Tab 2 histogram.
        - **Other top signals (`BounceRates`, `Administrative_Duration`, `Month_Nov`):** Bounce
          behavior, account/checkout page time, and November holiday traffic add smaller extra gains
          after the main engagement features.
        """
    )


# --- Tab 5: Classification Model ---
with tab5:
    st.header(f"Classification Model: {selected_model}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test Accuracy", f"{active_res['accuracy']:.2%}")
    m2.metric("Test Error Rate", f"{active_res['error_rate']:.2%}")
    m3.metric("Total Rows", f"{len(df):,}")
    m4.metric("Train Set (80%)", f"{len(active_res['X_train']):,}")
    m5.metric("Test Set (20%)", f"{len(active_res['X_test']):,}")

    st.divider()

    col_mod, col_flow = st.columns(2)
    with col_mod:
        st.subheader("About the Selected Model")
        if selected_model == "Random Forest Classifier":
            st.markdown(
                """
                **Random Forest Classifier (`n_estimators=100, random_state=42`)**

                Random Forest trains 100 decision trees on different random samples of the training
                data and combines their predictions by majority vote. It works well here because
                shopping behavior depends on cutoff patterns (like high `PageValues` combined with
                low `ExitRates`) and a mix of numeric and categorical columns.
                """
            )
        else:
            st.markdown(
                """
                **k-Nearest Neighbors (`n_neighbors=7`)**

                kNN classifies a new session by looking at the 7 closest training sessions in
                standardized feature space and taking a majority vote. It is a straightforward
                distance-based baseline, though it usually scores a bit lower than Random Forest
                when there are many one-hot encoded columns and sharp thresholds like `PageValues`.
                """
            )

    with col_flow:
        st.subheader("Train / Test Pipeline Steps")
        st.markdown(
            """
            1. Load all 12,330 sessions (14 numeric + 3 categorical features) and convert `Revenue` to `0` / `1`.
            2. Run a stratified 80/20 split (`random_state=42`) **before** any preprocessing.
            3. Fit `ColumnTransformer` on `X_train` only: median imputation + `StandardScaler` for
               numeric columns, and most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`
               for categorical columns.
            4. Fit the classifier on the transformed training set and score it once on the held-out
               20% test set.
            """
        )

    st.divider()

    col_cm, col_cmp = st.columns([1.2, 1.3])
    with col_cm:
        st.subheader(f"Confusion Matrix ({selected_model})")
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        sns.heatmap(
            active_res["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: No (0)", "Pred: Yes (1)"],
            yticklabels=["Actual: No (0)", "Actual: Yes (1)"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title("Test Set Confusion Matrix", fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_cmp:
        st.subheader("Model Comparison")
        cmp_df = pd.DataFrame(
            {
                "Model": ["Random Forest Classifier", "k-Nearest Neighbors (kNN)"],
                "Parameters": ["n_estimators=100, random_state=42", "n_neighbors=7"],
                "Test Accuracy": [f"{rf_res['accuracy']:.2%}", f"{knn_res['accuracy']:.2%}"],
                "Test Error Rate": [f"{rf_res['error_rate']:.2%}", f"{knn_res['error_rate']:.2%}"],
                "Status": [
                    "Active" if selected_model == "Random Forest Classifier" else "",
                    "Active" if selected_model == "k-Nearest Neighbors (kNN)" else "",
                ],
            }
        )
        st.dataframe(cmp_df, width="stretch", hide_index=True)

        st.markdown("**Per-Class Metrics (Test Set)**")
        rep = active_res["report"]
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


# --- Tab 6: Make a Prediction ---
with tab6:
    st.header("Make a Prediction")
    st.markdown(
        f"Fill in session details below and click **Predict** to run them directly through the "
        f"trained **{selected_model}** pipeline."
    )

    month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    months = [m for m in month_order if m in df["Month"].unique()] + [
        m for m in sorted(df["Month"].dropna().unique()) if m not in month_order
    ]
    visitors = sorted(df["VisitorType"].dropna().unique().tolist())

    os_opts = sorted(int(v) for v in df["OperatingSystems"].dropna().unique())
    browser_opts = sorted(int(v) for v in df["Browser"].dropna().unique())
    region_opts = sorted(int(v) for v in df["Region"].dropna().unique())
    traffic_opts = sorted(int(v) for v in df["TrafficType"].dropna().unique())

    default_os = int(df["OperatingSystems"].mode().iloc[0])
    default_browser = int(df["Browser"].mode().iloc[0])
    default_region = int(df["Region"].mode().iloc[0])
    default_traffic = int(df["TrafficType"].mode().iloc[0])

    with st.form("prediction_form"):
        st.subheader("1. Engagement & Rate Metrics")
        f1, f2, f3, f4 = st.columns(4)
        page_values = f1.number_input("PageValues", min_value=0.0, max_value=400.0, value=15.0, step=1.0)
        exit_rates = f2.number_input("ExitRates", min_value=0.0, max_value=0.20, value=0.02, step=0.005, format="%.4f")
        bounce_rates = f3.number_input("BounceRates", min_value=0.0, max_value=0.20, value=0.005, step=0.005, format="%.4f")
        special_day = f4.slider("SpecialDay", min_value=0.0, max_value=1.0, value=0.0, step=0.2)

        st.subheader("2. Page Counts & Durations (Seconds)")
        p1, p2, p3 = st.columns(3)
        administrative = p1.number_input("Administrative", min_value=0, max_value=30, value=2, step=1)
        administrative_duration = p1.number_input("Administrative_Duration", min_value=0.0, max_value=3500.0, value=60.0, step=10.0)

        informational = p2.number_input("Informational", min_value=0, max_value=25, value=0, step=1)
        informational_duration = p2.number_input("Informational_Duration", min_value=0.0, max_value=2600.0, value=0.0, step=10.0)

        product_related = p3.number_input("ProductRelated", min_value=0, max_value=750, value=25, step=1)
        product_related_duration = p3.number_input("ProductRelated_Duration", min_value=0.0, max_value=65000.0, value=900.0, step=50.0)

        st.subheader("3. Visitor & Session Details")
        c_ctx1, c_ctx2, c_ctx3 = st.columns(3)
        month_val = c_ctx1.selectbox("Month", options=months, index=months.index("Nov") if "Nov" in months else 0)
        visitor_val = c_ctx2.selectbox(
            "VisitorType",
            options=visitors,
            index=visitors.index("Returning_Visitor") if "Returning_Visitor" in visitors else 0,
        )
        weekend_bool = c_ctx3.selectbox(
            "Weekend",
            options=[False, True],
            format_func=lambda v: "Yes (Weekend)" if v else "No (Weekday)",
            index=0,
        )

        t1, t2, t3, t4 = st.columns(4)
        os_val = t1.selectbox("OperatingSystems", options=os_opts, index=os_opts.index(default_os))
        browser_val = t2.selectbox("Browser", options=browser_opts, index=browser_opts.index(default_browser))
        region_val = t3.selectbox("Region", options=region_opts, index=region_opts.index(default_region))
        traffic_val = t4.selectbox("TrafficType", options=traffic_opts, index=traffic_opts.index(default_traffic))

        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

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
                    "VisitorType": str(visitor_val),
                    "Weekend": "True" if weekend_bool else "False",
                }
            ]
        )[FEATURE_COLS]

        for col in CAT_COLS:
            input_df[col] = input_df[col].astype("object")

        pipe = active_res["pipeline"]
        pred = int(pipe.predict(input_df)[0])
        probs = pipe.predict_proba(input_df)[0]
        prob_no = float(probs[0])
        prob_yes = float(probs[1])

        st.divider()
        res_col, perf_col = st.columns([3, 2])

        with res_col:
            st.subheader("Prediction Result")
            if pred == 1:
                st.success("### WILL PURCHASE (Revenue = 1)")
            else:
                st.warning("### WILL NOT PURCHASE (Revenue = 0)")

            p_col1, p_col2 = st.columns(2)
            p_col1.metric("P(Will Purchase)", f"{prob_yes:.2%}")
            p_col2.metric("P(Will Not Purchase)", f"{prob_no:.2%}")

            st.caption("Purchase probability")
            st.progress(min(max(prob_yes, 0.0), 1.0))

        with perf_col:
            st.subheader("Model Test Performance")
            st.markdown(f"**Model:** `{selected_model}`")
            acc_col, err_col = st.columns(2)
            acc_col.metric("Test Accuracy", f"{active_res['accuracy']:.2%}")
            err_col.metric("Test Error Rate", f"{active_res['error_rate']:.2%}")
            st.caption(f"Based on the held-out 20% test set ({len(active_res['X_test']):,} sessions).")
