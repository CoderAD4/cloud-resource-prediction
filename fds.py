import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import random

# =========================
# DATA LOADER (Google Trace)
# =========================

def load_google_trace(path):
    df = pd.read_csv(path)

    df = df[["timestamp", "cpu_usage", "assigned_mem"]].dropna()

    # Normalize CPU + memory
    scaler = MinMaxScaler()
    df[["cpu_usage", "assigned_mem"]] = scaler.fit_transform(
        df[["cpu_usage", "assigned_mem"]]
    )

    return df

# =========================
# SEQUENCE CREATION
# =========================

def create_sequences(data, window=30):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window, 0])  # predict CPU
    return np.array(X), np.array(y)

# =========================
# LSTM MODEL
# =========================

def build_lstm(input_shape):
    model = models.Sequential([
        layers.LSTM(64, return_sequences=True, dropout=0.3),
        layers.LSTM(32, dropout=0.3),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# =========================
# UNCERTAINTY (MC DROPOUT)
# =========================

def mc_dropout_predict(model, X, n_samples=50):
    preds = []
    for _ in range(n_samples):
        preds.append(model(X, training=True).numpy())
    preds = np.array(preds)
    return preds.mean(axis=0), preds.std(axis=0)

# =========================
# AUTOSCALING POLICIES
# =========================

def baseline_policy(cpu):
    if cpu > 0.7:
        return "scale_up"
    elif cpu < 0.3:
        return "scale_down"
    return "hold"

def predictive_policy(pred, uncertainty):
    if pred + uncertainty > 0.75:
        return "scale_up"
    elif pred - uncertainty < 0.25:
        return "scale_down"
    return "hold"

# =========================
# RL AGENT
# =========================

class QAgent:
    def __init__(self):
        self.q = {}
        self.actions = ["scale_up", "scale_down", "hold"]
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.2

    def get_q(self, s, a):
        return self.q.get((s, a), 0)

    def choose_action(self, s):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        qs = [self.get_q(s, a) for a in self.actions]
        return self.actions[np.argmax(qs)]

    def update(self, s, a, r, s2):
        max_q = max([self.get_q(s2, x) for x in self.actions])
        target = r + self.gamma * max_q
        self.q[(s, a)] = self.get_q(s, a) + self.alpha * (target - self.get_q(s, a))

# =========================
# COST MODEL
# =========================

def cost_function(cpu, action):
    cost = cpu * 10
    penalty = 20 if cpu > 0.9 else 0
    action_cost = 2 if action != "hold" else 0
    return cost + penalty + action_cost

# =========================
# MAIN PIPELINE
# =========================

def run(path):
    df = load_google_trace(path)

    data = df[["cpu_usage", "assigned_mem"]].values

    X, y = create_sequences(data)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = build_lstm((X.shape[1], X.shape[2]))
    model.fit(X_train, y_train, epochs=20, batch_size=32)

    mean_pred, std_pred = mc_dropout_predict(model, X_test)

    rmse = np.sqrt(mean_squared_error(y_test, mean_pred))
    print("RMSE:", rmse)

    agent = QAgent()

    total_cost = 0

    for i in range(len(mean_pred)):
        state = int(mean_pred[i][0] * 10)

        action = agent.choose_action(state)

        cpu = y_test[i]
        cost = cost_function(cpu, action)
        reward = -cost

        agent.update(state, action, reward, state)

        total_cost += cost

    print("Total simulated cost:", total_cost)

if __name__ == "__main__":
    run(r"C:\Users\adhar\OneDrive\Desktop\FDS\vm_cpu_readings_month_aggregated_cpu_mem.csv")

