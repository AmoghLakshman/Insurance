
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, auc, classification_report)
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

st.set_page_config(layout="wide", page_title="Insurance Claims Dashboard")
st.title("Insurance Claims — Risk & Policy Status Dashboard")
@st.cache_data
def load_sample():
    return pd.read_csv("sample_insurance.csv")

def preprocess(df, drop_id_like=True):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    if drop_id_like:
        id_like = [c for c in df.columns if any(k in c.lower() for k in ("policy_no","policy no","policyno","id","name","no","number"))]
        df = df.drop(columns=[c for c in id_like if c in df.columns], errors='ignore')
    for c in df.select_dtypes(include=['object']).columns:
        df[c] = df[c].astype(str).str.strip()
    return df

def build_transformer(X):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object','category','bool']).columns.tolist()
    for c in num_cols.copy():
        if X[c].nunique() <= 10 and X[c].dtype.kind in 'iu':
            cat_cols.append(c); num_cols.remove(c)
    numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
    preprocessor = ColumnTransformer([("num", numeric_transformer, num_cols), ("cat", categorical_transformer, cat_cols)], remainder='drop')
    return preprocessor, num_cols, cat_cols

def train_models(X, y, random_state=42, n_estimators=100):
    preprocessor, num_cols, cat_cols = build_transformer(X)
    models = {
        "LogisticRegression": Pipeline([("preproc", preprocessor), ("clf", LogisticRegression(max_iter=1000))]),
        "RandomForest": Pipeline([("preproc", preprocessor), ("clf", RandomForestClassifier(n_estimators=n_estimators, random_state=random_state))])
    }
    if XGBClassifier is not None:
        models["XGBoost"] = Pipeline([("preproc", preprocessor), ("clf", XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=n_estimators, random_state=random_state))])
    trained = {}
    for name, pipe in models.items():
        pipe.fit(X, y)
        trained[name] = pipe
    return trained, num_cols, cat_cols

def compute_metrics(pipe, X_train, y_train, X_test, y_test):
    y_pred = pipe.predict(X_test)
    y_train_pred = pipe.predict(X_train)
    proba = None
    if hasattr(pipe.named_steps['clf'], "predict_proba"):
        proba = pipe.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    avg = "binary" if len(np.unique(y_test))==2 else "macro"
    prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
    rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)
    try:
        if proba is not None and proba.shape[1] > 1:
            auc_val = roc_auc_score(y_test, proba[:,1])
        else:
            auc_val = np.nan
    except Exception:
        auc_val = np.nan
    return {"accuracy":acc,"precision":prec,"recall":rec,"f1":f1,"auc":auc_val,"y_pred":y_pred,"y_train_pred":y_train_pred,"proba":proba}

def plot_confusion(cm, labels, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    st.pyplot(fig); plt.close(fig)

def df_to_download(df):
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf

st.sidebar.header("Data & Filters")
use_sample = st.sidebar.checkbox("Use sample dataset", value=True)
uploaded = st.sidebar.file_uploader("Or upload your CSV", type=["csv"])
if use_sample:
    df_raw = load_sample()
elif uploaded is not None:
    df_raw = pd.read_csv(uploaded)
else:
    st.sidebar.info("Choose sample or upload CSV to continue")
    st.stop()

df = preprocess(df_raw)
state_col = None
for c in df.columns:
    if c.lower() in ("pi_state","state","zone","region"):
        state_col = c; break
age_col = None
for c in df.columns:
    if c.lower() in ("pi_age","age"):
        age_col = c; break
st.sidebar.markdown("### Filters")
selected_states = []
if state_col:
    all_states = sorted(df[state_col].dropna().unique().tolist())
    selected_states = st.sidebar.multiselect("PI_STATE (multi-select)", options=all_states, default=all_states[:5])
else:
    st.sidebar.info("PI_STATE column not found in data; multiselect filter disabled.")
if age_col:
    min_age = int(np.nanmin(df[age_col].fillna(0)))
    max_age = int(np.nanmax(df[age_col].fillna(100)))
    age_range = st.sidebar.slider("PI_AGE range", min_value=min_age, max_value=max_age, value=(min_age, max_age))
else:
    age_range = None
    st.sidebar.info("PI_AGE column not found; age slider disabled.")
df_filtered = df.copy()
if state_col and selected_states:
    df_filtered = df_filtered[df_filtered[state_col].isin(selected_states)]
if age_col and age_range is not None:
    df_filtered = df_filtered[df_filtered[age_col].between(age_range[0], age_range[1], inclusive='both')]
st.sidebar.markdown("---")
st.sidebar.write(f"Filtered rows: {df_filtered.shape[0]}")
tab1, tab2, tab3 = st.tabs(["Dashboard (Charts)", "Models", "Upload & Predict"])
with tab1:
    st.header("Managerial Insights & Charts")
    st.markdown("These charts include actionable insights for risk management and claim processing. Use the sidebar filters to refine the analysis.")
    st.subheader("1) Approval rate by State (and volume)")
    if state_col and "POLICY_STATUS" in df_filtered.columns:
        pivot = df_filtered.groupby(state_col)["POLICY_STATUS"].value_counts().unstack(fill_value=0)
        positive = "Approved Death Claim" if "Approved Death Claim" in pivot.columns else pivot.columns[0]
        approval_rate = pivot[positive] / pivot.sum(axis=1)
        vol = pivot.sum(axis=1)
        fig, ax1 = plt.subplots(figsize=(10,4))
        ax1.bar(approval_rate.index, approval_rate.values, alpha=0.7)
        ax1.set_ylabel("Approval rate")
        ax1.set_xticklabels(approval_rate.index, rotation=45, ha="right")
        ax2 = ax1.twinx()
        ax2.plot(vol.index, vol.values, color="red", marker="o", label="Volume")
        ax2.set_ylabel("Volume")
        ax1.set_title("Approval rate by State with volume overlay")
        ax1.set_ylim(0,1)
        st.pyplot(fig); plt.close(fig)
    else:
        st.info("PI_STATE or POLICY_STATUS column missing for this chart.")
    st.subheader("2) SUM_ASSURED distribution by Policy Status (boxplot & means)")
    if "SUM_ASSURED" in df_filtered.columns and "POLICY_STATUS" in df_filtered.columns:
        fig, ax = plt.subplots(figsize=(8,4))
        sns.boxplot(x="POLICY_STATUS", y="SUM_ASSURED", data=df_filtered, ax=ax)
        ax.set_title("Sum assured by policy status")
        st.pyplot(fig); plt.close(fig)
        mean_tbl = df_filtered.groupby("POLICY_STATUS")["SUM_ASSURED"].agg(["mean","median","count"]).sort_values("mean", ascending=False)
        st.dataframe(mean_tbl)
    else:
        st.info("SUM_ASSURED or POLICY_STATUS missing.")
    st.subheader("3) PI_AGE vs SUM_ASSURED — relationship & high-risk pockets")
    if age_col and "SUM_ASSURED" in df_filtered.columns and "POLICY_STATUS" in df_filtered.columns:
        fig, ax = plt.subplots(figsize=(8,4))
        sns.scatterplot(data=df_filtered, x=age_col, y="SUM_ASSURED", hue="POLICY_STATUS", alpha=0.7, ax=ax)
        ax.set_title("Age vs Sum Assured by Policy Status")
        st.pyplot(fig); plt.close(fig)
        bins = pd.cut(df_filtered[age_col], bins=6)
        rej_rate = df_filtered.groupby(bins)["POLICY_STATUS"].apply(lambda s: (s!="Approved Death Claim").mean())
        st.line_chart(rej_rate.rename("Rejection rate by age bin"))
    else:
        st.info("Required columns for Age vs Sum assured chart missing.")
    st.subheader("4) Top REASON_FOR_CLAIM and their rejection rates")
    if "REASON_FOR_CLAIM" in df_filtered.columns and "POLICY_STATUS" in df_filtered.columns:
        top_reasons = df_filtered["REASON_FOR_CLAIM"].value_counts().nlargest(12).index.tolist()
        tmp = df_filtered[df_filtered["REASON_FOR_CLAIM"].isin(top_reasons)]
        counts = tmp["REASON_FOR_CLAIM"].value_counts().loc[top_reasons]
        rej = tmp.groupby("REASON_FOR_CLAIM")["POLICY_STATUS"].apply(lambda s: (s!="Approved Death Claim").mean()).loc[top_reasons]
        fig, ax1 = plt.subplots(figsize=(10,4))
        ax1.bar(counts.index, counts.values, alpha=0.7)
        ax1.set_ylabel("Count")
        ax2 = ax1.twinx()
        ax2.plot(rej.index, rej.values, color="red", marker="o", label="Rejection rate")
        ax2.set_ylabel("Rejection rate")
        ax1.set_xticklabels(counts.index, rotation=45, ha="right")
        ax1.set_title("Top reasons and rejection rates")
        st.pyplot(fig); plt.close(fig)
    else:
        st.info("REASON_FOR_CLAIM or POLICY_STATUS missing.")
    st.subheader("5) Occupation vs Gender approval heatmap (actionable: staffing & training)")
    if "PA...OCCUPATION" in df_filtered.columns and "PI_GENDER" in df_filtered.columns and "POLICY_STATUS" in df_filtered.columns:
        pivot = df_filtered.pivot_table(index="PA...OCCUPATION", columns="PI_GENDER", values="POLICY_STATUS", aggfunc=lambda s: (s=="Approved Death Claim").mean())
        counts = df_filtered["PA...OCCUPATION"].value_counts().nlargest(15).index
        pivot = pivot.loc[ pivot.index.intersection(counts) ]
        fig, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(pivot.fillna(0), annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
        ax.set_title("Approval rate heatmap (Occupation x Gender)")
        st.pyplot(fig); plt.close(fig)
    else:
        st.info("Occupational or demographic columns missing for heatmap.")
with tab2:
    st.header("Train & Evaluate Models to predict POLICY_STATUS")
    st.write("Choose target column and click Train. Models: Logistic Regression, Random Forest, XGBoost (if available).")
    target_candidates = [c for c in df.columns if df[c].nunique() <= 50 and c.lower().find("status")!=-1]
    if not target_candidates:
        target_candidates = [c for c in df.columns if df[c].nunique() <= 50]
    target_col = st.selectbox("Target column", options=target_candidates, index=0)
    test_size = st.slider("Test set proportion", 0.1, 0.4, 0.25)
    n_estimators = st.slider("n_estimators (RF/XGB)", 10, 300, 100)
    if st.button("Train all models (stratified split)"):
        df_train = df.dropna(subset=[target_col]).copy()
        X = df_train.drop(columns=[target_col]).copy()
        y = df_train[target_col].astype(str).copy()
        le = LabelEncoder(); y_enc = le.fit_transform(y)
        st.session_state['label_encoder'] = le
        X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=test_size, random_state=42, stratify=y_enc)
        with st.spinner("Training models..."):
            trained, num_cols, cat_cols = train_models(X_train, y_train, n_estimators=n_estimators)
        st.session_state['models_trained'] = trained
        st.session_state['num_cols'] = num_cols; st.session_state['cat_cols'] = cat_cols
        st.success("Models trained and stored in session. Now evaluating on hold-out test set.")
        metrics_list = []
        roc_fig, ax = plt.subplots(figsize=(6,5))
        colors = {"LogisticRegression":"tab:blue","RandomForest":"tab:green","XGBoost":"tab:red"}
        for name, pipe in trained.items():
            metrics = compute_metrics(pipe, X_train, y_train, X_test, y_test)
            metrics_list.append({"Model":name, "Accuracy":round(metrics["accuracy"],4),
                                 "Precision":round(metrics["precision"],4),"Recall":round(metrics["recall"],4),
                                 "F1":round(metrics["f1"],4),"AUC":round(metrics["auc"],4)})
            st.subheader(f"{name} — Confusion Matrix (test)")
            cm = confusion_matrix(y_test, metrics["y_pred"])
            plot_confusion(cm, le.classes_, title=f"{name} - Test Confusion Matrix")
            if metrics["proba"] is not None and metrics["proba"].shape[1]>1:
                fpr, tpr, _ = roc_curve(y_test, metrics["proba"][:,1])
                ax.plot(fpr, tpr, label=f"{name} (AUC={metrics['auc']:.3f})", color=colors.get(name))
        ax.plot([0,1],[0,1],'k--'); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curves"); ax.legend(); st.pyplot(roc_fig); plt.close(roc_fig)
        st.table(pd.DataFrame(metrics_list).set_index("Model"))
    else:
        st.info("Train models by pressing the button above.")
with tab3:
    st.header("Upload a new dataset and Predict POLICY_STATUS")
    st.write("After training models (in Models tab), upload a new CSV to predict. The output file can be downloaded with predicted label and probability.")
    up = st.file_uploader("Upload CSV file for prediction", type=["csv"])
    model_choice = st.selectbox("Choose trained model for prediction", options=["RandomForest","LogisticRegression","XGBoost"])
    if st.button("Predict and Download"):
        if 'models_trained' not in st.session_state:
            st.error("No trained models in session. Train models in the Models tab first.")
        elif up is None:
            st.error("Please upload a CSV file to predict.")
        else:
            df_new = pd.read_csv(up)
            df_pre = preprocess(df_new)
            if model_choice not in st.session_state['models_trained']:
                st.error(f"Model {model_choice} not available (XGBoost may be missing).")
            else:
                pipe = st.session_state['models_trained'][model_choice]
                try:
                    preds = pipe.predict(df_pre)
                    proba = pipe.predict_proba(df_pre) if hasattr(pipe.named_steps['clf'], "predict_proba") else None
                    if 'label_encoder' in st.session_state:
                        le = st.session_state['label_encoder']
                        pred_labels = le.inverse_transform(preds.astype(int))
                    else:
                        pred_labels = preds.astype(str)
                    out = df_new.copy()
                    out["PREDICTED_POLICY_STATUS"] = pred_labels
                    if proba is not None:
                        if proba.shape[1] == 2:
                            out["PRED_PROB_POS"] = proba[:,1]
                        else:
                            out["PRED_PROB_MAX"] = proba.max(axis=1)
                    buf = df_to_download(out)
                    st.download_button("Download predictions CSV", data=buf, file_name="predictions_with_status.csv", mime="text/csv")
                    st.success(f"Predicted {len(out)} rows.")
                except Exception as e:
                    st.error("Prediction failed. Reason: " + str(e))
st.sidebar.markdown("---")
st.sidebar.markdown("Built for insurance claims manager workflow. Train models before using Upload & Predict.")
