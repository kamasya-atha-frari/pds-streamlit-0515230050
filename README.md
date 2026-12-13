# Online Shoppers Purchasing Intention — Classification Web Application

**Programming for Data Science — Term Project**

- **Student Name:** Kamasya Atha Frari
- **Student Number:** 0515230050
- **Live Streamlit App:** https://pds-app-0515230050-zrdk2nbbvhnnkmnmrzuobu.streamlit.app

---

## Project Description

This interactive Streamlit web application explores and models the **Online Shoppers Purchasing Intention Dataset** from the UCI Machine Learning Repository (Dataset ID: `468`). The objective is to predict whether an e-commerce visitor session will end with a completed purchase (`Revenue = 1`) or without a purchase (`Revenue = 0`) using session navigation metrics, engagement durations, Google Analytics rates, and visitor attributes.

The application follows a strict, leakage-free machine learning workflow:

1. **Data Overview:** Business motivation, dataset schema, descriptive statistics, and class imbalance inspection.
2. **Data Visualization:** Exploratory box plot, interactive KDE histogram, and scatter plot with analytical interpretations.
3. **Data Pre-processing:** Missing-value audit, numeric correlation heatmap, feature-scale analysis, and a before-and-after preview of training-only standardization and one-hot encoding.
4. **Feature Importance:** Ranked predictor importances fitted strictly on the processed training set, linked back to exploratory visual findings.
5. **Classification Model:** Interactive comparison between **Random Forest Classifier** (`n_estimators=100, random_state=42`) and **k-Nearest Neighbors (kNN)** (`n_neighbors=7`) inside a unified `scikit-learn` `ColumnTransformer` + `Pipeline`, evaluated on a stratified 80/20 train-test split.
6. **Make a Prediction:** Interactive session-input form that passes raw user inputs directly through the trained `Pipeline` to output the predicted class (`WILL PURCHASE` / `WILL NOT PURCHASE`), class probabilities, and test-set performance context.

---

## Dataset Citation & Source

- **Dataset Name:** Online Shoppers Purchasing Intention Dataset
- **Repository Link:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **UCI ML Repository ID:** `468` (loaded programmatically via `ucimlrepo.fetch_ucirepo(id=468)`)
- **Size:** 12,330 user sessions (each belonging to a different user over a 1-year period), 17 predictive features (14 numeric, 3 categorical), and 1 binary target (`Revenue`).

**Citation:**
> Sakar, C. O., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

---

## Local Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create and Activate a Virtual Environment (Recommended)
```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```

The application will open automatically in your default web browser at `http://localhost:8501`.

---

## Project Structure

```text
.
├── app.py              # Main Streamlit application (6-tab analytics & ML workflow)
├── requirements.txt    # Python package dependencies
└── README.md           # Project documentation, setup guide, references, and AI statement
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

AI assistance was used during the development of this project to help structure the Streamlit application layout, organize the `scikit-learn` preprocessing and modeling pipeline, and debug implementation details. All data analysis steps, anti-leakage design decisions (stratified splitting prior to fitting transformers), feature interpretations, model evaluations, and final code outputs were reviewed, verified, and validated by the student to ensure accuracy and alignment with course requirements.
