# Online Shoppers Purchasing Intention - Streamlit App

**Programming for Data Science - Term Project**

- **Student Name:** Kamasya Atha Frari
- **Student Number:** 0515230050
- **Live Streamlit App:** https://pds-app-0515230050-zrdk2nbbvhnnkmnmrzuobu.streamlit.app

---

## Project Description

This Streamlit web app explores the **Online Shoppers Purchasing Intention Dataset** from the UCI Machine Learning Repository (ID: `468`) and builds a binary classification model to predict whether an e-commerce visit ends in a purchase (`Revenue = 1`) or not (`Revenue = 0`).

The app is organized into six tabs:

1. **Data Overview:** Dataset background, business context, sample rows, column types, `describe()` summary tables, and target class balance.
2. **Data Visualization:** Box plot of `PageValues` by `Revenue`, an interactive KDE histogram for browsing duration and rate metrics, and a scatter plot of `BounceRates` vs. `ExitRates`.
3. **Data Pre-processing:** Missing value check, correlation heatmap of numeric features, before-and-after preview of training data transformations, and a feature scale comparison explaining why `StandardScaler` is used.
4. **Feature Importance:** Random Forest feature rankings fit only on the training set, with a Top 10 horizontal bar chart linked back to the Tab 2 plots.
5. **Classification Model:** Comparison between **Random Forest Classifier** (`n_estimators=100, random_state=42`) and **k-Nearest Neighbors (kNN)** (`n_neighbors=7`), both using the same 80/20 stratified split and `ColumnTransformer` + `Pipeline` setup to prevent data leakage.
6. **Make a Prediction:** An interactive form where you can enter session metrics and get a live `WILL PURCHASE` / `WILL NOT PURCHASE` prediction with class probabilities alongside the model's test accuracy and error rate.

---

## Dataset Citation & Source

- **Dataset Name:** Online Shoppers Purchasing Intention Dataset
- **UCI Link:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **UCI ID:** `468` (loaded via `ucimlrepo.fetch_ucirepo(id=468)`)
- **Size:** 12,330 sessions (one per unique user over a 1-year period), 14 numeric predictors, 3 categorical predictors, and 1 binary target (`Revenue`).

**Citation:**
> Sakar, C. O., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

---

## Local Setup Instructions

1. Clone this repository and enter the project folder:
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```

2. Create and activate a virtual environment (optional, recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\activate         # Windows PowerShell
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

The app will open in your browser at `http://localhost:8501`.

---

## Project Files

```text
.
├── app.py              # Main Streamlit app with all 6 tabs and ML pipeline
├── requirements.txt    # Python dependencies
└── README.md           # Project overview, setup steps, references, and AI use statement
```

---

## Academic References

1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31(10), 6893–6908. https://doi.org/10.1007/s00521-018-3523-0
2. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
4. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27. https://doi.org/10.1109/TIT.1967.1053964
5. Kelly, M., Longjohn, R., & Nottingham, K. The UCI Machine Learning Repository. https://archive.ics.uci.edu

---

## AI Use Statement

I used **Google Gemini** and **Antigravity IDE** during this project to help structure the Streamlit tabs, verify the `scikit-learn` preprocessing and modeling pipeline, and debug layout formatting issues. All code, visualizations, model metrics, and prediction outputs were manually tested and verified by me before submission.
