import pandas as pd

try:
    from fuzzy.rules import fuzzy_features
except ImportError:
    from rules import fuzzy_features

FUZZY_COLUMNS = ["Fuzzy_Score", "Fuzzy_Low", "Fuzzy_Medium", "Fuzzy_High"]


def add_fuzzy_features(df):
    out = df.copy()
    feats = fuzzy_features(out)
    feats[:, 0] = feats[:, 0] / 100.0
    for i, name in enumerate(FUZZY_COLUMNS):
        out[name] = feats[:, i]
    return out