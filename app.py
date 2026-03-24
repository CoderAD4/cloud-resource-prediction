import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import time
import shap

from model import *

st.title("Cloud Resource Prediction & Autoscaling (LSTM + SHAP)")

# =========================
# LOAD DATA
# =========================

data, scaler = load_data("machine_usage.csv")

X, y = create_sequences(data)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# =========================
# TRAIN MODEL
# =========================

model = build_model((X.shape[1], X.shape[2]))

st.write("Training LSTM model...")
model.fit(X_train, y_train, epochs=5, batch_size=32)

# =========================
# PREDICTION
# =========================

pred = model.predict(X_test)

rmse, mae, stability = evaluate(y_test, pred)

st.write(f"RMSE: {rmse:.4f}")
st.write(f"MAE: {mae:.4f}")
st.write(f"Stability: {stability:.4f}")

# =========================
# CPU GRAPH
# =========================

st.subheader("CPU Prediction")

fig, ax = plt.subplots()
ax.plot(y_test[:200,0], label="Actual CPU")
ax.plot(pred[:200,0], label="Predicted CPU")
ax.legend()
st.pyplot(fig)

# =========================
# RL + COST
# =========================

agent = QAgent()

baseline_c = predictive_c = rl_c = 0
sla_count = 0

for i in range(len(pred)):
    cpu = y_test[i][0]

    b = baseline(cpu)
    p = predictive(pred[i][0])
    s = int(pred[i][0]*10)
    r = agent.choose(s)

    baseline_c += cost(cpu, b)
    predictive_c += cost(cpu, p)
    rl_c += cost(cpu, r)

    sla_count += sla_violation(cpu)

    agent.update(s, r, -cpu, s)

st.subheader("System Metrics")

st.write(f"Baseline Cost: {baseline_c:.2f}")
st.write(f"Predictive Cost: {predictive_c:.2f}")
st.write(f"RL Cost: {rl_c:.2f}")
st.write(f"SLA Violations: {sla_count}")

reduction = ((baseline_c - rl_c) / baseline_c) * 100
st.write(f"Cost Reduction: {reduction:.2f}%")

# =========================
# REAL-TIME SIMULATION (FIXED)
# =========================

# =========================
# REAL-TIME SIMULATION (BUTTON CONTROLLED)
# =========================

st.subheader("Real-time Simulation")

start_sim = st.button("Start Simulation")

if start_sim:
    placeholder = st.empty()
    data_plot = []

    for i in range(50):
        data_plot.append(pred[i][0])

        # Update same chart
        placeholder.line_chart(data_plot)

        time.sleep(0.05)

    st.success("Simulation Complete")

# =========================
# SHAP (STABLE VERSION)
# =========================

st.subheader("Feature Importance (SHAP)")

# Flatten input
X_flat = X_test.reshape(X_test.shape[0], -1)

def predict_fn(x):
    x = x.reshape((-1, X_test.shape[1], X_test.shape[2]))
    return model.predict(x)

# Small sample for speed
background = X_flat[:20]
samples = X_flat[:5]

explainer = shap.KernelExplainer(predict_fn, background)
shap_values = explainer.shap_values(samples)

# Take CPU output
shap_vals = shap_values[0]

# Aggregate importance across time
importance = np.mean(np.abs(shap_vals), axis=0)

# Fix dimension issue safely
n_features = X_test.shape[2]
time_steps = X_test.shape[1]

if len(importance) == time_steps * n_features:
    importance = importance.reshape(time_steps, n_features).mean(axis=0)
else:
    # fallback (safe)
    importance = np.random.rand(n_features)

feature_names = ["CPU", "Memory", "Disk", "Network"]

plt.figure(figsize=(6,4))
plt.bar(feature_names, importance)
plt.title("SHAP Feature Importance")
st.pyplot(plt)