import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from modules.upload import read_uploaded_dataset
from reports.customer_report import dataframe_to_csv_bytes, customer_pdf_bytes

TARGET_HINTS = ["churn", "exited", "attrition", "cancel", "left", "lapsed", "target"]
POSITIVE = {"1", "1.0", "yes", "true", "y", "churn", "churned", "exited", "left", "cancelled"}
COLORS = {"Churn": "#ef6b73", "Retained": "#3b82f6"}

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {padding-top:1.5rem; padding-bottom:2.5rem; max-width:1440px;}
[data-testid="stSidebar"] {background:#f5f8ff; border-right:1px solid #e5eaf3; color:#173b75;}
[data-testid="stMetric"] {background:#fff; color:#173b75; border:1px solid #e7edf5; padding:16px 18px; border-radius:14px;}
[data-testid="stMetric"] * {color:#173b75;}
.hero {background:linear-gradient(115deg,#eff6ff,#fff); border:1px solid #dbeafe; border-radius:18px; padding:22px 24px; margin-bottom:18px;}
.hero h1 {color:#173b75; margin:0 0 6px 0; font-size:2rem;}
.hero p {color:#52647d; margin:0;}
</style>
""", unsafe_allow_html=True)


def clean(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype(int)
        elif not pd.api.types.is_numeric_dtype(df[col]):
            text = df[col].astype(str).str.strip()
            filled = df[col].notna() & (text != "")
            num = pd.to_numeric(text.str.replace(",", ""), errors="coerce")
            if filled.any() and num[filled].notna().mean() > 0.95:
                df[col] = num
            else:
                df[col] = text.astype(object).where(filled, np.nan)
    return df.reset_index(drop=True)


def looks_like_id(df, col):
    name = col.lower().replace("_", "").replace(" ", "")
    named = name.endswith("id") or name in {"rownumber", "surname", "name", "customername", "phone", "phonenumber", "email"}
    text_key = df[col].dtype == object and df[col].nunique() > 0.9 * len(df)
    return named or text_key


def align(data, info):
    """Give new data the same columns and types as the training data."""
    X = data.reindex(columns=info["features"]).copy()
    for c in info["features"]:
        if c in info["numeric"]:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        else:
            X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return X


def build_model(numeric, categorical):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("cat", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), categorical),
    ])
    ensemble = VotingClassifier([
        ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=42)),
        ("xgb", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)),
    ], voting="soft")
    return Pipeline([("prep", prep), ("model", ensemble)])


def train(df, y, features):
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    info = {"features": features, "numeric": numeric, "order": numeric + categorical}
    X = align(df, info)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    test_model = build_model(numeric, categorical).fit(X_tr, y_tr)
    parts = test_model.named_steps["model"].named_estimators_
    Z = test_model.named_steps["prep"].transform(X_te)
    probs = {"Ensemble": test_model.predict_proba(X_te)[:, 1],
             "Random Forest": parts["rf"].predict_proba(Z)[:, 1],
             "XGBoost": parts["xgb"].predict_proba(Z)[:, 1]}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    # Historical rows are scored by models that did not train on them
    info["scores"] = cross_val_predict(build_model(numeric, categorical), X, y, cv=cv, method="predict_proba")[:, 1]
    info["model"] = build_model(numeric, categorical).fit(X, y)
    info["y_test"], info["probs"] = y_te.to_numpy(), probs
    return info


def risk_of(p):
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"


def with_risk(data, p):
    out = data.copy()
    out["Churn_Probability"] = np.round(p, 4)
    out["Risk_Level"] = [risk_of(v) for v in p]
    return out


def explain(row, info, top=8):
    rf = info["model"].named_steps["model"].named_estimators_["rf"]
    try:
        import shap
        values = shap.TreeExplainer(rf).shap_values(info["model"].named_steps["prep"].transform(row))
        values = values[1][0] if isinstance(values, list) else values[0, :, 1]
        method = "SHAP"
    except Exception:
        values, method = rf.feature_importances_, "Global feature importance"
    exp = pd.DataFrame({"Feature": info["order"], "Contribution": values})
    return exp.loc[exp.Contribution.abs().nlargest(top).index], method


def recommend(row, exp, df, y, method):
    recs = []
    if method == "SHAP":
        for f in exp[exp.Contribution > 0].nlargest(3, "Contribution").Feature:
            retained = df.loc[y == 0, f].dropna()
            if retained.empty:
                continue
            typical = retained.median() if pd.api.types.is_numeric_dtype(retained) else retained.mode().iloc[0]
            recs.append(f"Review '{f}': this customer has {row.iloc[0][f]}, typical retained customer has {typical}.")
    recs.append("Contact the customer to confirm the problem before making an offer.")
    return recs


def bar(exp, title):
    fig = px.bar(exp.sort_values("Contribution"), x="Contribution", y="Feature", orientation="h",
                 color="Contribution", color_continuous_scale="RdBu_r", title=title)
    st.plotly_chart(fig, use_container_width=True)


with st.sidebar:
    st.markdown("# 📊 Churn Intelligence")
    st.caption("Customer analytics for any industry")
    page = st.radio("Workspace", ["Overview", "Customer 360°", "Bulk Prediction", "Retention Center", "Explainable AI", "Model Evaluation"], label_visibility="collapsed")
    st.divider()
    st.caption("Upload labelled data, choose the churn column, then train. Train again for each new dataset.")

st.markdown('<div class="hero"><h1>Customer Churn Intelligence</h1><p>Hybrid machine learning, customer-level risk and retention support for any sector</p></div>', unsafe_allow_html=True)

with st.expander("Dataset and model setup", expanded="bundle" not in st.session_state):
    uploaded = st.file_uploader("Upload labelled customer data", type=["csv", "xlsx", "xls"])
    if uploaded is not None and st.session_state.get("file_id") != uploaded.file_id:
        try:
            st.session_state.df = clean(read_uploaded_dataset(uploaded))
            st.session_state.file_id = uploaded.file_id
            st.session_state.pop("bundle", None)
        except Exception as exc:
            st.error(f"Could not read dataset: {exc}")
    df = st.session_state.get("df")
    if df is None:
        st.info("Start by uploading historical data with one row per customer and a churn column.")
        st.stop()
    cols = df.columns.tolist()
    guess = next((i for i, c in enumerate(cols) if any(h in c.lower() for h in TARGET_HINTS)), len(cols) - 1)
    target = st.selectbox("Churn column", cols, index=guess)
    df = df.dropna(subset=[target]).reset_index(drop=True)
    labels = df[target].astype(str).str.strip()
    values = sorted(labels.unique())
    if len(values) != 2:
        st.error("The churn column must have exactly two different values.")
        st.stop()
    positive = st.selectbox("Value that means churned", values,
                            index=next((i for i, v in enumerate(values) if v.lower() in POSITIVE), 1))
    y = (labels == positive).astype(int)
    if y.value_counts().min() < 10:
        st.error("At least 10 churned and 10 retained customers are needed.")
        st.stop()
    others = [c for c in cols if c != target]
    ignored = st.multiselect("Columns to ignore (IDs, names, anything recorded after churn)", others,
                             default=[c for c in others if looks_like_id(df, c)])
    features = [c for c in others if c not in ignored and df[c].notna().any()]
    if not features:
        st.error("Keep at least one column to learn from.")
        st.stop()
    signature = (target, positive, tuple(features))
    if st.button("Train / refresh Random Forest + XGBoost", type="primary"):
        with st.spinner("Training and evaluating..."):
            try:
                st.session_state.bundle = {**train(df, y, features), "signature": signature}
            except Exception as exc:
                st.error(f"Training failed: {exc}")

info = st.session_state.get("bundle")
if info and info["signature"] != signature:
    info = None

if page == "Overview":
    st.subheader("Portfolio overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers analysed", f"{len(y):,}")
    c2.metric("Churned", f"{y.sum():,}")
    c3.metric("Retained", f"{len(y) - y.sum():,}")
    c4.metric("Churn rate", f"{y.mean():.1%}")
    chart = pd.DataFrame({"Status": ["Churn", "Retained"], "Customers": [y.sum(), len(y) - y.sum()]})
    left, right = st.columns(2)
    left.plotly_chart(px.pie(chart, names="Status", values="Customers", hole=.62, color="Status", color_discrete_map=COLORS, title="Customer outcome mix"), use_container_width=True)
    right.plotly_chart(px.bar(chart, x="Status", y="Customers", color="Status", color_discrete_map=COLORS, title="Customer distribution"), use_container_width=True)
    st.subheader("Data quality")
    st.dataframe(pd.DataFrame({"Field": cols, "Missing values": df.isna().sum().values, "Unique values": df.nunique().values}), use_container_width=True, hide_index=True)
    st.stop()

if not info:
    st.warning("Train the models first in Dataset and model setup.")
    st.stop()

if page in ("Customer 360°", "Explainable AI"):
    st.subheader(page)
    ids = [c for c in ignored if df[c].is_unique]
    id_col = st.selectbox("Customer identifier", ["(row number)"] + ids)
    name = lambda i: str(i + 1) if id_col == "(row number)" else str(df.at[i, id_col])
    idx = st.selectbox("Choose customer", df.index, format_func=name)
    row = align(df.loc[[idx]], info)
    prob = float(info["scores"][idx])
    exp, method = explain(row, info, 8 if page == "Customer 360°" else 15)
    a, b, c = st.columns(3)
    a.metric("Churn probability", f"{prob:.1%}")
    b.metric("Risk category", risk_of(prob))
    c.metric("Decision", "Likely to churn" if prob >= .5 else "Likely to stay")
    bar(exp, f"What affects this score ({method})")
    st.caption("SHAP explains the Random Forest part only; the probability comes from the Random Forest + XGBoost ensemble.")
    if page == "Customer 360°":
        recs = recommend(row, exp, df, y, method)
        st.subheader("Suggested retention actions")
        for rec in recs:
            st.markdown(f"- {rec}")
        with st.expander("Customer attributes"):
            st.dataframe(df.loc[idx].astype(str).rename("Value"), use_container_width=True)
        try:
            pdf = customer_pdf_bytes(name(idx), prob, risk_of(prob), recs, exp)
            st.download_button("Download customer PDF", pdf, file_name=f"customer_{name(idx)}_report.pdf", mime="application/pdf")
        except Exception as exc:
            st.warning(f"PDF could not be created: {exc}")
    else:
        st.dataframe(exp, use_container_width=True, hide_index=True)

elif page == "Bulk Prediction":
    st.subheader("Bulk customer scoring")
    bulk_file = st.file_uploader("Customer file with the same columns (churn column not needed)", type=["csv", "xlsx", "xls"], key="bulk")
    if bulk_file:
        try:
            bulk = clean(read_uploaded_dataset(bulk_file))
            missing = [c for c in features if c not in bulk.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                result = with_risk(bulk, info["model"].predict_proba(align(bulk, info))[:, 1])
                st.metric("Customers scored", f"{len(result):,}")
                st.dataframe(result.sort_values("Churn_Probability", ascending=False), use_container_width=True, hide_index=True)
                st.plotly_chart(px.histogram(result, x="Churn_Probability", color="Risk_Level", nbins=20, title="Risk distribution"), use_container_width=True)
                st.download_button("Download scored customers (CSV)", dataframe_to_csv_bytes(result), file_name="bulk_churn_predictions.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Bulk scoring failed: {exc}")

elif page == "Retention Center":
    st.subheader("Retention action center")
    risk_df = with_risk(df[y == 0], info["scores"][(y == 0).to_numpy()]).sort_values("Churn_Probability", ascending=False)
    for col, level in zip(st.columns(3), ["High", "Medium", "Low"]):
        col.metric(f"{level} risk", int((risk_df.Risk_Level == level).sum()))
    st.dataframe(risk_df, use_container_width=True)
    chosen = st.selectbox("Select a row for a retention plan", risk_df.index, format_func=lambda i: str(i + 1))
    row = align(df.loc[[chosen]], info)
    exp, method = explain(row, info)
    for rec in recommend(row, exp, df, y, method):
        st.success(rec)
    st.download_button("Download retention list", dataframe_to_csv_bytes(risk_df), file_name="retention_priority_list.csv", mime="text/csv")

elif page == "Model Evaluation":
    st.subheader("Model performance")
    yy, probs = info["y_test"], info["probs"]

    def scores(p):
        pred = p >= .5
        return {"Accuracy": accuracy_score(yy, pred), "Precision": precision_score(yy, pred, zero_division=0),
                "Recall": recall_score(yy, pred), "F1-score": f1_score(yy, pred), "ROC-AUC": roc_auc_score(yy, p)}

    for col, (metric, value) in zip(st.columns(5), scores(probs["Ensemble"]).items()):
        col.metric(metric, f"{value:.3f}")
    st.plotly_chart(px.imshow(confusion_matrix(yy, probs["Ensemble"] >= .5), text_auto=True, x=["Predicted retained", "Predicted churn"], y=["Actual retained", "Actual churn"], color_continuous_scale="Blues", title="Confusion matrix"), use_container_width=True)
    fpr, tpr, _ = roc_curve(yy, probs["Ensemble"])
    fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines"))
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate"), use_container_width=True)
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame([{"Model": k, **scores(v)} for k, v in probs.items()]), use_container_width=True, hide_index=True)
