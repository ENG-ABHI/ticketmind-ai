import pandas as pd


def load_tickets(file_path):
    data = pd.read_csv(file_path)

    X = data["text"]
    y = data["intent"]

    return X, y