import pandas as pd
from sklearn.preprocessing import MinMaxScaler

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