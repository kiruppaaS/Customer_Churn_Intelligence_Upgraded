import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from modules.upload import read_uploaded_dataset
from modules.preprocessing import clean_dataframe
from modules.analysis import get_churn_summary, normalize_target
from modules.training import train_models
from modules.prediction import predict_probabilities
from modules.risk_analysis import add_risk_labels, risk_category
from modules.explainability import explain_customer
from modules.recommendation import generate_recommendations
from reports.customer_report import dataframe_to_csv_bytes, customer_pdf_bytes

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="🏦", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --brand:#2563eb; }
.block-container {padding-top:1.5rem; padding-bottom:2.5rem; max-width:1440px;}
[data-testid="stSidebar"] {background:#f5f8ff; border-right:1px solid #e5eaf3;}
[data-testid="stMetric"] {background:#ffffff; border:1px solid #e7edf5; padding:16px 18px; border-radius:14px; box-shadow:0 2px 8px rgba(25,45,80,.04);}
.hero {background:linear-gradient(115deg,#eff6ff,#ffffff); border:1px solid #dbeafe; border-radius:18px; padding:22px 24px; margin-bottom:18px;}
.hero h1 {color:#173b75; margin:0 0 6px 0; font-size:2rem;}
.hero p {color:#52647d; margin:0;}
section[data-testid="stVerticalBlock"] div[data-testid="stForm"] {border:1px solid #e7edf5; border-radius:14px; padding:16px;}
</style>
""", unsafe_allow_html=True)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
REQUIRED = ["random_forest.pkl", "xgboost.pkl", "preprocessing.pkl"]

@st.cache_resource
def load_models():
    if not all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in REQUIRED):
        return None
    return (joblib.load(os.path.join(MODEL_DIR, REQUIRED[0])),
            joblib.load(os.path.join(MODEL_DIR, REQUIRED[1])),
            joblib.load(os.path.join(MODEL_DIR, REQUIRED[2])))

def show_prediction(row, probability, artifacts, rf):
    risk = risk_category(float(probability))
    a,b,c = st.columns(3)
    a.metric("Churn probability", f"{probability:.1%}")
    b.metric("Risk category", risk)
    c.metric("Model decision", "Likely to churn" if probability >= .5 else "Likely to stay")
    st.progress(float(np.clip(probability,0,1)))
    explanation, method = explain_customer(row, artifacts["preprocessor"], rf)
    st.subheader(f"Why this prediction? · {method}")
    if not explanation.empty:
        fig = px.bar(explanation.sort_values("Contribution"), x="Contribution", y="Feature", orientation="h",
                     color="Contribution", color_continuous_scale="RdBu", title="Top customer-level feature contributions")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Positive contribution increases the model's churn score; negative contribution reduces it. If SHAP is unavailable, the fallback is global feature importance, not a customer-specific explanation.")
    recs = generate_recommendations(row, explanation)
    st.subheader("Suggested retention actions")
    for rec in recs:
        st.markdown(f"- {rec}")
    return risk, recs, explanation

with st.sidebar:
    st.markdown("# 🏦 Churn Intelligence")
    st.caption("Bank customer analytics platform")
    page = st.radio("WORKSPACE", ["Overview", "Customer 360°", "Bulk Prediction", "Retention Center", "Explainable AI", "Model Evaluation"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Getting started**")
    st.caption("Upload a labelled CSV/Excel dataset, select its churn target, then train the models. Saved models can be reused after deployment if the model files are included.")

st.markdown('<div class="hero"><h1>Customer Churn Intelligence</h1><p>Hybrid machine learning · Customer-level risk · Explainable predictions · Retention decision support</p></div>', unsafe_allow_html=True)

with st.expander("Dataset and model setup", expanded="uploaded_df" not in st.session_state):
    uploaded = st.file_uploader("Upload labelled customer data", type=["csv","xlsx","xls"], key="dataset_uploader")
    if uploaded is not None:
        try:
            st.session_state["uploaded_df"] = clean_dataframe(read_uploaded_dataset(uploaded))
            st.success(f"Loaded {len(st.session_state['uploaded_df']):,} rows and {len(st.session_state['uploaded_df'].columns)} columns.")
        except Exception as exc:
            st.error(f"Could not read dataset: {exc}")
    df_raw = st.session_state.get("uploaded_df")
    if df_raw is not None:
        targets = [c for c in df_raw.columns if c.lower() in {"exited","churn","churned","churn_status","attrition","target"}]
        target_default = targets[0] if targets else df_raw.columns[-1]
        target_col = st.selectbox("Churn target column", df_raw.columns.tolist(), index=df_raw.columns.get_loc(target_default), key="target_select")
        norm = normalize_target(df_raw[target_col])
        valid = norm.notna()
        labelled_df = df_raw.loc[valid].copy()
        labelled_df[target_col] = norm.loc[valid].astype(int)
        st.session_state["labelled_df"] = labelled_df
        st.session_state["target_col"] = target_col
        if labelled_df.empty or labelled_df[target_col].nunique()!=2:
            st.error("Target column must contain both churn and non-churn classes (0 and 1).")
        else:
            st.caption(f"{len(labelled_df):,} labelled rows · {int(labelled_df[target_col].sum()):,} churn cases")
            if st.button("Train / refresh Random Forest + XGBoost", type="primary"):
                with st.spinner("Training models and evaluating the ensemble..."):
                    try:
                        metrics, X, y, X_test, y_test, rf_model, xgb_model, preprocessor = train_models(labelled_df, target_col, MODEL_DIR)
                        st.session_state["metrics"] = metrics
                        st.session_state["evaluation_data"] = {"y_test": y_test.tolist(), "ensemble_probability": metrics.get("ensemble_probabilities", [])}
                        load_models.clear()
                        st.success("Models trained and saved. You can now use the workspaces.")
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")

labelled_df = st.session_state.get("labelled_df")
target_col = st.session_state.get("target_col")
loaded = load_models()
if loaded:
    rf, xgb, artifacts = loaded
else:
    rf = xgb = artifacts = None

if labelled_df is None:
    st.info("Start by uploading a historical labelled customer dataset in **Dataset and model setup**.")
    st.markdown("**Expected:** one row per customer and a churn target such as `Exited` or `Churn` (1 = churn, 0 = retained).")
    st.stop()

summary = get_churn_summary(labelled_df, target_col)

if page == "Overview":
    st.subheader("Portfolio overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Customers analysed", f"{summary['total']:,}")
    c2.metric("Churned customers", f"{summary['churn']:,}")
    c3.metric("Retained customers", f"{summary['non_churn']:,}")
    c4.metric("Historical churn rate", f"{summary['churn_pct']:.1f}%")
    left,right = st.columns([1,1])
    with left:
        chart = pd.DataFrame({"Status":["Churn","Retained"],"Customers":[summary['churn'],summary['non_churn']]})
        st.plotly_chart(px.pie(chart,names="Status",values="Customers",hole=.62,title="Customer outcome mix",color="Status",color_discrete_map={"Churn":"#ef6b73","Retained":"#3b82f6"}),use_container_width=True)
    with right:
        st.plotly_chart(px.bar(chart,x="Status",y="Customers",color="Status",title="Customer distribution",color_discrete_map={"Churn":"#ef6b73","Retained":"#3b82f6"}),use_container_width=True)
    st.subheader("Data quality snapshot")
    quality = pd.DataFrame({"Field":labelled_df.columns,"Missing values":labelled_df.isna().sum().values,"Unique values":labelled_df.nunique(dropna=True).values})
    st.dataframe(quality,use_container_width=True,hide_index=True)
    st.caption("Historical dataset statistics describe the uploaded data; they are not a live view of a bank's current customer base.")

elif page == "Customer 360°":
    st.subheader("Customer 360° profile")
    if rf is None:
        st.warning("Train the models first. If you deployed the app recently, upload the training dataset and train once.")
    else:
        feature_cols = artifacts["feature_columns"]
        customer_id_cols = [c for c in labelled_df.columns if c.lower() in {"customerid","customer_id","id","rowid"}]
        id_col = st.selectbox("Customer identifier", ["(row number)"]+customer_id_cols)
        idx = st.selectbox("Choose customer", labelled_df.index.tolist(), format_func=lambda i: str(labelled_df.loc[i,id_col]) if id_col!="(row number)" else f"Customer row {i}")
        raw = labelled_df.loc[[idx]]
        row = raw.reindex(columns=feature_cols)
        _,_,probs = predict_probabilities(row,rf,xgb,artifacts["preprocessor"])
        prob=float(probs[0]); risk,recs,explain=show_prediction(row,prob,artifacts,rf)
        with st.expander("Customer attributes"):
            st.dataframe(raw.T.rename(columns={idx:"Value"}),use_container_width=True)
        customer_id = str(raw.iloc[0][id_col]) if id_col!="(row number)" else str(idx)
        st.download_button("Download customer PDF",customer_pdf_bytes(customer_id,prob,risk,recs,explain),file_name=f"customer_{customer_id}_churn_report.pdf",mime="application/pdf")

elif page == "Bulk Prediction":
    st.subheader("Bulk customer scoring")
    st.write("Upload a customer file with the same predictor columns used during training. A churn target column is not required.")
    if rf is None:
        st.warning("Train the models first.")
    else:
        bulk_file=st.file_uploader("Customer file (CSV or Excel)",type=["csv","xlsx","xls"],key="bulk_file")
        if bulk_file:
            try:
                bulk=clean_dataframe(read_uploaded_dataset(bulk_file))
                Xbulk=bulk.drop(columns=[target_col],errors="ignore").drop(columns=artifacts.get("id_columns",[]),errors="ignore")
                missing=[c for c in artifacts["feature_columns"] if c not in Xbulk.columns]
                if missing:
                    st.error("Missing required model features: "+", ".join(missing))
                else:
                    Xbulk=Xbulk.reindex(columns=artifacts["feature_columns"])
                    _,_,p=predict_probabilities(Xbulk,rf,xgb,artifacts["preprocessor"])
                    result=add_risk_labels(bulk,p)
                    st.session_state["bulk_results"]=result
                    st.metric("Customers scored",f"{len(result):,}")
                    st.dataframe(result.sort_values("Churn_Probability",ascending=False),use_container_width=True,hide_index=True)
                    st.download_button("Download scored customers (CSV)",dataframe_to_csv_bytes(result),file_name="bulk_churn_predictions.csv",mime="text/csv")
            except Exception as exc: st.error(f"Bulk scoring failed: {exc}")
        if "bulk_results" in st.session_state:
            br=st.session_state["bulk_results"]
            st.plotly_chart(px.histogram(br,x="Churn_Probability",color="Risk_Level",nbins=20,title="Bulk customer churn-risk distribution"),use_container_width=True)

elif page == "Retention Center":
    st.subheader("Retention action center")
    if rf is None: st.warning("Train the models first.")
    else:
        active=labelled_df[labelled_df[target_col]==0].copy()
        Xactive=active.drop(columns=[target_col]+artifacts.get("id_columns",[]),errors="ignore").reindex(columns=artifacts["feature_columns"])
        _,_,p=predict_probabilities(Xactive,rf,xgb,artifacts["preprocessor"])
        risk_df=add_risk_labels(active,p).sort_values("Churn_Probability",ascending=False)
        a,b,c=st.columns(3)
        a.metric("High risk",int((risk_df.Risk_Level=="High").sum()))
        b.metric("Medium risk",int((risk_df.Risk_Level=="Medium").sum()))
        c.metric("Low risk",int((risk_df.Risk_Level=="Low").sum()))
        st.caption("These are model scores for rows historically labelled retained; confirm current customer status before operational use.")
        st.dataframe(risk_df,use_container_width=True,hide_index=True)
        chosen=st.selectbox("Select a customer for a retention plan",risk_df.index.tolist())
        chosen_row=Xactive.loc[[chosen]]
        recs=generate_recommendations(chosen_row)
        st.markdown("**Suggested next-best actions**")
        for rec in recs: st.success(rec)
        st.download_button("Download retention list",dataframe_to_csv_bytes(risk_df),file_name="retention_priority_list.csv",mime="text/csv")

elif page == "Explainable AI":
    st.subheader("Explainable AI workbench")
    if rf is None: st.warning("Train the models first.")
    else:
        feature_cols=artifacts["feature_columns"]
        idx=st.selectbox("Choose customer row",labelled_df.index.tolist(),key="shap_customer")
        row=labelled_df.loc[[idx]].reindex(columns=feature_cols)
        _,_,p=predict_probabilities(row,rf,xgb,artifacts["preprocessor"])
        st.metric("Ensemble churn probability",f"{float(p[0]):.1%}")
        exp,method=explain_customer(row,artifacts["preprocessor"],rf,max_features=15)
        st.info(f"Explanation method: {method}")
        if not exp.empty:
            st.plotly_chart(px.bar(exp.sort_values("Contribution"),x="Contribution",y="Feature",orientation="h",color="Contribution",color_continuous_scale="RdBu",title="Feature contribution / importance"),use_container_width=True)
            st.dataframe(exp,use_container_width=True,hide_index=True)
        else: st.warning("Explanation is unavailable for this model/data combination.")
        st.caption("SHAP values explain the Random Forest model, while the displayed churn probability comes from the equal-weight Random Forest + XGBoost ensemble. The two are related but not identical.")

elif page == "Model Evaluation":
    st.subheader("Model performance laboratory")
    metrics=st.session_state.get("metrics")
    if not metrics:
        st.info("Train / refresh models to calculate test-set metrics.")
    else:
        cols=st.columns(5)
        for col,name in zip(cols,["Accuracy","Precision","Recall","F1-score","ROC-AUC"]):
            val=metrics.get(name)
            col.metric(name,"N/A" if val is None or pd.isna(val) else f"{val:.3f}")
        st.caption("Metrics are calculated on the held-out test split. Accuracy alone can be misleading for imbalanced churn datasets.")
        cm=np.array(metrics["Confusion matrix"])
        fig=px.imshow(cm,text_auto=True,x=["Predicted retained","Predicted churn"],y=["Actual retained","Actual churn"],color_continuous_scale="Blues",title="Ensemble confusion matrix")
        st.plotly_chart(fig,use_container_width=True)
        if "y_test" in st.session_state.get("evaluation_data",{}) and st.session_state["evaluation_data"].get("ensemble_probability"):
            from sklearn.metrics import roc_curve
            yy=np.array(st.session_state["evaluation_data"]["y_test"])
            pp=np.array(st.session_state["evaluation_data"]["ensemble_probability"])
            if len(np.unique(yy))==2:
                fpr,tpr,_=roc_curve(yy,pp)
                st.plotly_chart(go.Figure(go.Scatter(x=fpr,y=tpr,mode="lines",name="Ensemble ROC")).add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(dash="dash",color="gray")).update_layout(title="ROC curve",xaxis_title="False positive rate",yaxis_title="True positive rate"),use_container_width=True)
        st.text(metrics.get("Classification report",""))
        if metrics.get("Model comparison"):
            comparison=pd.DataFrame(metrics["Model comparison"])
            st.subheader("Individual model comparison")
            st.dataframe(comparison,use_container_width=True,hide_index=True)
