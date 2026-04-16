import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from PIL import Image
import base64
import os

# -----------------------------
# App Configuration
# -----------------------------
st.set_page_config(page_title="Schmersal Energy Prediction", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {background-color: #f5f5f5;}
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Add Schmersal Logo (Top-right)
# -----------------------------
logo_path = "schmersal_logo.png"  # Make sure your image is in the same folder

if os.path.exists(logo_path):
    st.markdown(
        f"""
        <div style="display:flex; justify-content:flex-end; align-items:center;">
            <img src="data:image/png;base64,{base64.b64encode(open(logo_path, "rb").read()).decode()}"
                 width="160" style="margin-top:-70px; margin-right:10px;">
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------
# Title & Header
# -----------------------------
st.title("⚙️ Schmersal Energy Prediction App")
st.markdown("### AI-powered anomaly detection & energy consumption forecasting")

# -----------------------------
# File Upload Section
# -----------------------------
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV or Excel)", type=["csv", "xlsx"])
provider = st.text_input("🏢 Enter Dataset Provider Name")

# -----------------------------
# Simulated Cleaning Script
# -----------------------------
def simulated_cleaning(df):
    st.info("🧹 Running simulated cleaning script...")
    df = df.copy()
    df = df.dropna(how="all")
    df = df.loc[:, df.columns.notna()]

    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass

    df = df.dropna(axis=1, how="all")
    df = df.fillna(df.mean(numeric_only=True))
    return df

# -----------------------------
# Isolation Forest Anomaly Detection
# -----------------------------
def detect_anomalies(df, contamination=0.05):
    st.info("🔍 Detecting anomalies using Isolation Forest...")
    iso = IsolationForest(contamination=contamination, random_state=42)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        st.warning("⚠️ No numeric data found for anomaly detection.")
        return df, 0
    preds = iso.fit_predict(numeric_df)
    df["Anomaly"] = np.where(preds == -1, "Anomaly", "Normal")
    return df, np.sum(preds == -1)

# -----------------------------
# Build and Train Neural Network
# -----------------------------
def build_and_train_nn(X_train, y_train, X_val, y_val, epochs=200, batch_size=32):
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=epochs,
                        batch_size=batch_size,
                        callbacks=[es],
                        verbose=0)
    return model, history

# -----------------------------
# App Logic
# -----------------------------
if uploaded_file is not None:
    st.success("✅ File uploaded successfully!")
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"❌ Error loading file: {e}")
        st.stop()

    df = simulated_cleaning(df)

    # Show dataset preview
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head())

    # Anomaly detection
    df, anomalies = detect_anomalies(df)
    total_points = len(df)
    normal_points = total_points - anomalies

    st.markdown(f"**Dataset provider:** {provider}  \n"
                f"**Total rows:** {len(df)}  \n"
                f"**Normal points:** {normal_points}  \n"
                f"**Anomalies detected:** {anomalies}")

    st.write("---")

    # -----------------------------
    # Model Training Section
    # -----------------------------
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        st.error("⚠️ Need at least one feature column and one target column.")
        st.stop()

    target_col = st.selectbox("🎯 Select Target Column (Energy consumption variable):", numeric_df.columns)
    X = numeric_df.drop(columns=[target_col])
    y = numeric_df[target_col]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Neural Network model
    st.info("🚀 Training Neural Network model...")
    model, history = build_and_train_nn(X_train_scaled, y_train, X_test_scaled, y_test, epochs=200)

    # Evaluate model
    preds = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    st.success("✅ Model training completed successfully!")
    st.markdown(f"**MSE:** {mse:.4f}  |  **MAE:** {mae:.4f}  |  **R² Score:** {r2:.4f}")

    # -----------------------------
    # Visualization: Predicted vs Actual
    # -----------------------------
    st.subheader("📊 Predicted vs Actual Energy Use")

    fig, ax = plt.subplots(figsize=(7,5))
    ax.scatter(y_test, preds, color='royalblue', alpha=0.7)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax.set_xlabel("Actual Energy Use")
    ax.set_ylabel("Predicted Energy Use")
    ax.set_title("Predicted vs Actual Energy Consumption")
    st.pyplot(fig)

    # -----------------------------
    # Training Loss Curve
    # -----------------------------
    st.subheader("📈 Training Loss Curve")
    fig2, ax2 = plt.subplots(figsize=(7,4))
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.legend()
    ax2.set_title("Training vs Validation Loss")
    st.pyplot(fig2)

    st.success("✅ Simulation Complete - Schmersal Energy Prediction ready!")

else:
    st.info("⬆️ Please upload a dataset (CSV or Excel) to begin.")
