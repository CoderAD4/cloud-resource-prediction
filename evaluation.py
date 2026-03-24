import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluate(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    stability = np.std(y_pred)
    return rmse, mae, stability

def cost(cpu, action):
    return cpu*10 + (20 if cpu>0.9 else 0) + (2 if action!="hold" else 0)

def sla_violation(cpu):
    return 1 if cpu>0.9 else 0