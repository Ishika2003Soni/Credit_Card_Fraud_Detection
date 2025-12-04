# app.py (Advanced Version B) - Fraud Detector with Gauge, Login, Admin, SQLite history
# Requirements:
# pip install streamlit pandas numpy scikit-learn joblib plotly sqlalchemy seaborn matplotlib

import os
import joblib
import sqlite3
import time
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
)

# -------------------------
# Page config (MUST be first Streamlit command)
# -------------------------
st.set_page_config(page_title="🔒 Fraud Detector — Advanced UI", layout="wide")

# -------------------------
# App constants / paths
# -------------------------
DATA_PATH = "creditcard.csv"             # Put dataset here
MODEL_PATH = "credit_fraud_model.pkl"    # Where model is saved
SQLITE_DB = "predictions_history.db"     # History stored here (safer than CSV)

# Demo credentials (replace for production)
CREDENTIALS = {
    "admin": {"password": "admin123", "role": "admin"},
    "user": {"password": "user123", "role": "user"}
}

# -------------------------
# Helper: SQLite history functions
# -------------------------
def init_db(db_path: str = SQLITE_DB):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    cur = conn.cursor()
    # columns: auto create columns for model_features at runtime; store JSON for extra if needed
    cur.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        user TEXT,
        inputs TEXT,
        prediction INTEGER,
        probability REAL
    );
    """)
    conn.commit()
    return conn

def save_history_sql(conn, username: str, inputs: Dict, prediction: int, probability: float):
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO history (timestamp, user, inputs, prediction, probability) VALUES (?, ?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), username, str(inputs), int(prediction), float(probability))
    )
    conn.commit()

def load_history_sql(conn, limit: int = 200):
    cur = conn.cursor()
    cur.execute("SELECT id, timestamp, user, inputs, prediction, probability FROM history ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    # convert to DataFrame
    cols = ["id", "timestamp", "user", "inputs", "prediction", "probability"]
    df = pd.DataFrame(rows, columns=cols)
    return df

def clear_history_sql(conn):
    cur = conn.cursor()
    cur.execute("DELETE FROM history;")
    conn.commit()

# -------------------------
# Load dataset (cached)
# -------------------------
@st.cache_data(ttl=3600)
def load_dataset(path=DATA_PATH):
    if not os.path.exists(path):
        return None
    df_local = pd.read_csv(path)
    return df_local

df = load_dataset()
if df is None:
    st.warning("creditcard.csv not found in the app folder. Place the dataset and rerun.")
    st.stop()

if "Class" not in df.columns:
    st.error("Dataset must include 'Class' column (target).")
    st.stop()

# determine features automatically (V1..V28 usually present)
base_features = [f"V{i}" for i in range(1, 29) if f"V{i}" in df.columns]
# include Amount and Time if present
if "Amount" in df.columns:
    base_features.append("Amount")
if "Time" in df.columns:
    base_features.append("Time")

model_features = base_features[:]  # features used by model

# -------------------------
# Model: load or quick-train
# -------------------------
def train_quick_model(df_local, features: List[str]):
    X = df_local[features].values
    y = df_local["Class"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
    }
    return clf, metrics

def load_model(path=MODEL_PATH):
    if os.path.exists(path):
        try:
            model_loaded = joblib.load(path)
            return model_loaded, None
        except Exception:
            # corrupted model -> retrain
            pass
    model, metrics = train_quick_model(df, model_features)
    joblib.dump(model, path)
    return model, metrics

model, last_metrics = load_model()

# -------------------------
# Initialize DB
# -------------------------
conn = init_db()

# -------------------------
# Authentication / Session management
# -------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user = None
    st.session_state.role = None

# Sidebar login UI (if not logged in)
with st.sidebar:
    st.title("🔐 Login")
    if not st.session_state.logged_in:
        username_input = st.text_input("Username")
        password_input = st.text_input("Password", type="password")
        if st.button("Login"):
            if username_input in CREDENTIALS and CREDENTIALS[username_input]["password"] == password_input:
                st.session_state.logged_in = True
                st.session_state.user = username_input
                st.session_state.role = CREDENTIALS[username_input]["role"]
                st.success(f"Welcome {username_input} ({st.session_state.role})")
                # force rerun so UI updates
                st.rerun()
            else:
                st.error("Invalid credentials. Try admin/admin123 or user/user123")
        st.info("Demo credentials: admin/admin123  •  user/user123")
        st.stop()
    else:
        st.markdown(f"**Signed in:** {st.session_state.user} ({st.session_state.role})")
        if st.button("Logout"):
            # clear session and rerun
            st.session_state.clear()
            st.rerun()

# -------------------------
# App layout: advanced tabs
# -------------------------
tabs = st.tabs(["🔮 Predict", "📊 Visuals", "🧾 History"] + (["⚙️ Admin"] if st.session_state.role == "admin" else []))
tab_predict = tabs[0]
tab_visuals = tabs[1]
tab_history = tabs[2]
tab_admin = tabs[3] if st.session_state.role == "admin" else None

# Utility: compute fraud risk label
def risk_label(prob: float) -> str:
    if prob >= 0.75:
        return "High"
    if prob >= 0.4:
        return "Medium"
    return "Low"

# -------------------------
# PREDICT TAB
# -------------------------
with tab_predict:
    st.header("🔮 Fraud Prediction")
    st.markdown("Enter transaction values (auto-detected features from dataset). Use **Auto-fill** to load sample rows.")
    st.markdown("---")

    # Precompute medians for defaults
    medians = df[model_features].median()

    # IMPORTANT: if we have pending_fill in session_state, apply it before creating widgets
    if "pending_fill" in st.session_state:
        # pending_fill is a dict {feature: value}
        for feat_name, val in st.session_state.pending_fill.items():
            key = f"in_{feat_name}"
            # only set if not already a widget value (we still set session_state default)
            st.session_state[key] = float(val)
        # remove pending fill after applying
        del st.session_state["pending_fill"]

    # layout inputs in grid
    cols_per_row = 4
    input_cols = st.columns(cols_per_row)
    for i, feat in enumerate(model_features):
        key = f"in_{feat}"
        default_value = float(medians[feat]) if feat in medians else 0.0
        # if not in session_state set to default to make widget controlled
        if key not in st.session_state:
            st.session_state[key] = default_value

        col = input_cols[i % cols_per_row]
        if feat.lower() == "amount":
            col.number_input(label=f"{feat} (Amount)", min_value=0.0, value=float(st.session_state[key]), step=1.0, key=key, format="%.2f")
        else:
            # show a hint range based on median
            low_hint = float(default_value - 4.0)
            high_hint = float(default_value + 4.0)
            if low_hint >= high_hint: low_hint, high_hint = default_value - 2.0, default_value + 2.0
            col.slider(label=f"{feat} (typical {low_hint:.2f}–{high_hint:.2f})", min_value=float(low_hint), max_value=float(high_hint), value=float(st.session_state[key]), step=0.01, key=key)

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("Auto-fill: Random Row"):
            sample = df.sample(1).iloc[0]
            st.session_state["pending_fill"] = {feat: sample[feat] for feat in model_features}
            st.rerun()
    with c2:
        if st.button("Auto-fill: Random Normal"):
            sample = df[df["Class"] == 0].sample(1).iloc[0]
            st.session_state["pending_fill"] = {feat: sample[feat] for feat in model_features}
            st.rerun()
    with c3:
        if st.button("Auto-fill: Random Fraud"):
            fr = df[df["Class"] == 1]
            if len(fr) > 0:
                sample = fr.sample(1).iloc[0]
                st.session_state["pending_fill"] = {feat: sample[feat] for feat in model_features}
                st.rerun()
            else:
                st.warning("No fraud rows in dataset to sample.")
    with c4:
        if st.button("Reset to Medians"):
            st.session_state["pending_fill"] = {feat: medians[feat] for feat in model_features}
            st.rerun()

    st.markdown("---")
    st.write("You can tweak the values above. When ready, click Predict below.")

    # Validate and predict
    if st.button("🔍 Predict Fraud / Not-Fraud"):
        # build row safely from session_state
        try:
            row = [float(st.session_state[f"in_{feat}"]) for feat in model_features]
        except Exception as e:
            st.error(f"Invalid input: {e}")
            row = None

        if row is not None:
            # model predict & probability
            try:
                pred = int(model.predict([row])[0])
                proba = float(model.predict_proba([row])[0][1]) if hasattr(model, "predict_proba") else float(model.predict([row])[0])
            except Exception as e:
                st.error(f"Model prediction failed: {e}")
                pred = None
                proba = 0.0

            if pred is not None:
                label = "Fraud" if pred == 1 else "Normal"
                pct = int(round(proba * 100))
                risk = risk_label(proba)

                # show textual result
                if pred == 1:
                    st.error(f"⚠️ Predicted: {label} — Fraud probability: {pct}% ({risk} risk)")
                else:
                    st.success(f"✅ Predicted: {label} — Fraud probability: {pct}% ({risk} risk)")

                # show gauge via Plotly
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=proba * 100,
                    number={'suffix': "%"},
                    title={'text': f"Fraud Probability — {label}"},
                    delta={'reference': 50, 'increasing': {'color': "red"}},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkred" if pred == 1 else "darkgreen"},
                        'steps': [
                            {'range': [0, 40], 'color': "lightgreen"},
                            {'range': [40, 75], 'color': "yellow"},
                            {'range': [75, 100], 'color': "red"}
                        ],
                        'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': proba * 100}
                    }
                ))
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

                # save history into sqlite
                inputs_dict = {feat: float(st.session_state[f"in_{feat}"]) for feat in model_features}
                save_history_sql(conn, st.session_state.user, inputs_dict, pred, proba)
                st.success("Prediction saved to history (SQLite).")
                # provide csv download of the single prediction
                single_df = pd.DataFrame([{**inputs_dict, "prediction": pred, "probability": proba}])
                st.download_button("Download prediction as CSV", single_df.to_csv(index=False), file_name="prediction_single.csv", mime="text/csv")

# -------------------------
# VISUALS TAB
# -------------------------
with tab_visuals:
    st.header("📊 Visualizations & Heatmaps")
    st.markdown("Dataset snapshot and helpful visualizations.")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Dataset summary (first rows)")
        st.dataframe(df.head(8))

    with c2:
        st.subheader("Class distribution")
        fig, ax = plt.subplots()
        sns.countplot(x=df["Class"], ax=ax)
        ax.set_xticklabels(["Normal (0)", "Fraud (1)"])
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("Correlation heatmap (select features)")
    # show smaller subset for readability when many features
    sel = model_features[:16] if len(model_features) > 16 else model_features
    corr = df[sel + ["Class"]].corr()
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax2)
    st.pyplot(fig2)

    st.markdown("---")
    st.subheader("Amount distribution (log scale)")
    if "Amount" in df.columns:
        fig3, ax3 = plt.subplots()
        sns.histplot(np.log1p(df["Amount"]), bins=40, ax=ax3)
        st.pyplot(fig3)
    else:
        st.info("No 'Amount' column available in dataset.")

# -------------------------
# HISTORY TAB
# -------------------------
with tab_history:
    st.header("🧾 Prediction History (SQLite)")
    st.markdown("Stored in `predictions_history.db`. Admins can clear history from Admin tab.")

    # Attempt to read; if error show guidance
    try:
        hist_df = load_history_sql(conn, limit=500)
        if hist_df.empty:
            st.info("No predictions saved yet.")
        else:
            # pretty up the inputs column by limiting length
            hist_df_display = hist_df.copy()
            hist_df_display["inputs_preview"] = hist_df_display["inputs"].str.slice(0, 200)
            st.dataframe(hist_df_display[["id", "timestamp", "user", "inputs_preview", "prediction", "probability"]])
            st.download_button("Download full history CSV", hist_df.to_csv(index=False), file_name="predictions_full_history.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Failed to read history DB: {e}")
        st.info("If DB is corrupted you can remove the file `predictions_history.db` and rerun app to reset history.")

# -------------------------
# ADMIN TAB (only visible to admin)
# -------------------------
if tab_admin:
    with tab_admin:
        st.header("⚙️ Admin Dashboard")
        st.markdown("Admin actions: retrain model, view dataset summary, inspect feature importance, clear history.")

        # show last training metrics if present
        if last_metrics:
            st.metric("Last quick training accuracy", f"{last_metrics.get('accuracy', 0):.3f}")
            st.write(last_metrics)

        # Retrain section
        st.markdown("### Retrain model (quick)")
        st.info("This retrains a RandomForest quickly on the dataset. For production prepare a proper training pipeline.")
        if st.button("Retrain and save model"):
            with st.spinner("Retraining (fast)..."):
                model_new, metrics_new = train_quick_model(df, model_features)
                joblib.dump(model_new, MODEL_PATH)
                st.success("Model retrained and saved.")
                st.json(metrics_new)
                # update in-memory model
                model = model_new

        st.markdown("---")
        st.subheader("Dataset summary")
        st.write(df.describe())

        st.markdown("---")
        st.subheader("Feature importance (top 20 if available)")
        try:
            if hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
                imp_df = pd.DataFrame({"feature": model_features, "importance": imp}).sort_values("importance", ascending=False).head(20)
                fig_imp, ax_imp = plt.subplots(figsize=(8, 6))
                sns.barplot(data=imp_df, x="importance", y="feature", ax=ax_imp)
                st.pyplot(fig_imp)
            else:
                st.info("Loaded model does not provide feature_importances_.")
        except Exception as e:
            st.error(f"Could not compute/import feature importances: {e}")

        st.markdown("---")
        st.subheader("History management")
        try:
            rows_count = load_history_sql(conn, limit=1).shape[0]
        except Exception:
            rows_count = None
        st.write("History DB file:", SQLITE_DB, "Current rows (preview):", rows_count if rows_count is not None else "unknown")
        if st.button("Clear history (DELETE ALL)"):
            clear_history_sql(conn)
            st.success("History cleared (all rows removed).")

        if st.button("Export history to CSV now"):
            df_hist = load_history_sql(conn, limit=10000)
            st.download_button("Download history CSV", df_hist.to_csv(index=False), file_name="history_export.csv", mime="text/csv")

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.caption("Advanced demo: Fraud Detector with gauge, SQLite-backed history, admin retrain. For production: secure authentication, robust training pipeline, monitoring and validation.")
