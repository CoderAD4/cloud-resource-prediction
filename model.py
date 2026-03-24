import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import layers, models
from sklearn.metrics import mean_squared_error, mean_absolute_error
import random

# =========================
# LOAD DATA
# =========================

def load_data(path):
    df = pd.read_csv(path, nrows=30000, header=None)

    df.columns = [
        "machine_id","timestamp","cpu_util","mem_util",
        "disk_io","network_io","cpu_usage","mem_usage","num_tasks"
    ]

    df = df[[
        "timestamp","cpu_util","mem_util","disk_io","network_io"
    ]].dropna()

    for col in ["cpu_util","mem_util","disk_io","network_io"]:
        df[col] /= 100.0

    df.columns = ["timestamp","cpu","memory","disk","network"]

    scaler = MinMaxScaler()
    data = scaler.fit_transform(df[["cpu","memory","disk","network"]])

    return data, scaler

# =========================
# SEQUENCES
# =========================

def create_sequences(data, window=30):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window, :2])  # CPU + MEMORY
    return np.array(X), np.array(y)

# =========================
# LSTM MODEL ONLY
# =========================

def build_model(input_shape):
    model = models.Sequential([
        layers.LSTM(64, return_sequences=True),
        layers.LSTM(32),
        layers.Dense(2)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# =========================
# EVALUATION
# =========================

def evaluate(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    stability = np.std(y_pred)
    return rmse, mae, stability

# =========================
# POLICIES
# =========================

def baseline(cpu):
    return "up" if cpu > 0.7 else "down" if cpu < 0.3 else "hold"

def predictive(pred):
    return "up" if pred > 0.75 else "down" if pred < 0.25 else "hold"

def cost(cpu, action):
    return cpu*10 + (20 if cpu > 0.9 else 0) + (2 if action != "hold" else 0)

def sla_violation(cpu):
    return 1 if cpu > 0.9 else 0

# =========================
# RL AGENT
# =========================

class QAgent:
    def __init__(self):
        self.q = {}
        self.actions = ["up","down","hold"]
        self.alpha = 0.1
        self.gamma = 0.9

    def get(self, s, a):
        return self.q.get((s,a), 0)

    def choose(self, s):
        if random.random() < 0.2:
            return random.choice(self.actions)
        return self.actions[np.argmax([self.get(s,a) for a in self.actions])]

    def update(self, s, a, r, s2):
        self.q[(s,a)] = self.get(s,a) + self.alpha * (
            r + self.gamma * max([self.get(s2,x) for x in self.actions])
            - self.get(s,a)
        )