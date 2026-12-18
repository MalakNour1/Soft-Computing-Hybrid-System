import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fuzzy.fuzzy_system import add_fuzzy_features, FUZZY_COLUMNS
from fuzzy.membership import fuzzify
from fuzzy.rules import rules
from hybrid.hybrid_model import HybridNeuroFuzzy
from nn.metrics import accuracy, precision, recall, f1_score, confusion_counts

DATA = "Data Cleaned"
OUT = "results"
SEEDS = [0, 1, 2, 3, 4]
METRICS = ("accuracy", "precision", "recall", "f1")
SYSTEMS = {"NN baseline": False, "Hybrid": True}

RUN_TUNING = False
BEST = {
    "NN baseline": {"hidden": 128, "learning_rate": 0.1},
    "Hybrid":      {"hidden": 128, "learning_rate": 0.1},
}

COL_MAP = {"income": "MonthlyIncome", "age": "Age", "followups": "NumberOfFollowups",
           "passport": "Passport", "product": "ProductPitched", "married": "IsMarried"}


def load(name):
    return add_fuzzy_features(pd.read_csv(f"{DATA}/Travel_{name}.csv"))


def best_threshold(y, scores):
    grid = np.arange(0.05, 0.95, 0.01)
    return max(grid, key=lambda t: f1_score(y, (scores >= t).astype(int)))


def tune(data):
    rows = []
    for name, use_fuzzy in SYSTEMS.items():
        for hidden, lr in itertools.product([16, 32, 64, 128], [0.05, 0.1]):
            f1s = []
            for seed in (0, 1, 2):
                np.random.seed(seed)
                m = HybridNeuroFuzzy(use_fuzzy=use_fuzzy, hidden=hidden, learning_rate=lr)
                m.fit(data["train"])
                m.tune_threshold(data["val"])
                f1s.append(m.evaluate(data["val"])["f1"])
            rows.append({"system": name, "hidden": hidden, "learning_rate": lr,
                         "val_f1_mean": np.mean(f1s), "val_f1_std": np.std(f1s)})
            print(rows[-1])
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/tuning_results.csv", index=False)
    print("\nBest configuration per system (validation F1):")
    best_rows = table.loc[table.groupby("system")["val_f1_mean"].idxmax()]
    print(best_rows.to_string(index=False))
    return {r.system: {"hidden": int(r.hidden), "learning_rate": float(r.learning_rate)}
            for r in best_rows.itertuples()}


def evaluate_fuzzy_only(data):
    y_val = data["val"]["ProdTaken"].to_numpy()
    y_test = data["test"]["ProdTaken"].to_numpy()
    thr = best_threshold(y_val, data["val"]["Fuzzy_Score"].to_numpy())
    pred = (data["test"]["Fuzzy_Score"].to_numpy() >= thr).astype(int)
    return thr, {"accuracy": accuracy(y_test, pred), "precision": precision(y_test, pred),
                 "recall": recall(y_test, pred), "f1": f1_score(y_test, pred)}


def train_system(name, use_fuzzy, data):
    runs, best_model, best_val = [], None, -1
    for seed in SEEDS:
        np.random.seed(seed)
        m = HybridNeuroFuzzy(use_fuzzy=use_fuzzy, **BEST[name]).fit(data["train"], data["val"])
        m.tune_threshold(data["val"])
        val_f1 = m.evaluate(data["val"])["f1"]
        runs.append(m.evaluate(data["test"]))
        if val_f1 > best_val:
            best_model, best_val = m, val_f1
    return runs, best_model


def summarize(runs):
    return {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
            for k in METRICS}


def print_summary(name, summary, extra=""):
    print(f"{name} {extra}")
    for k in METRICS:
        print(f"  {k:<10} {summary[k][0]:.3f} +- {summary[k][1]:.3f}")


def plot_loss(model, path):
    plt.figure(figsize=(7, 4))
    plt.plot(model.history, label="Training loss")
    plt.plot(model.val_history, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Hybrid model: loss per epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(models, test_df, path):
    y = test_df["ProdTaken"].to_numpy()
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
    for ax, (name, m) in zip(axes, models.items()):
        tp, fp, fn, tn = confusion_counts(y, m.predict(test_df))
        cm = [[tn, fp], [fn, tp]]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i][j] > tn / 2 else "black")
        ax.set_xticks([0, 1], ["Not reserved", "Reserved"])
        ax.set_yticks([0, 1], ["Not reserved", "Reserved"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name} (test)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_comparison(summaries, path):
    width = 0.25
    x = np.arange(len(METRICS))
    plt.figure(figsize=(8, 4))
    for i, (name, s) in enumerate(summaries.items()):
        plt.bar(x + i * width, [s[k][0] for k in METRICS], width,
                yerr=[s[k][1] for k in METRICS], capsize=3, label=name)
    plt.xticks(x + width, METRICS)
    plt.ylim(0, 1)
    plt.title("Test results (mean +- std over seeds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def explain_customer(df, idx, prob, threshold):
    row = df.iloc[idx]
    memberships = fuzzify({v: float(row[c]) for v, c in COL_MAP.items()})
    print(f"\nCustomer #{idx}: actual={'Reserved' if row['ProdTaken'] == 1 else 'Not reserved'} | "
          f"hybrid probability={prob:.2f} -> {'Reserved' if prob >= threshold else 'Not reserved'} | "
          f"fuzzy score={row['Fuzzy_Score']:.2f}")
    fired = []
    for antecedents, out in rules:
        strength = min(memberships[var][name] for var, name in antecedents)
        if strength >= 0.5:
            fired.append(f"  [{out.upper():<6}] " + " & ".join(f"{v}={n}" for v, n in antecedents)
                         + f"  (strength {strength:.2f})")
    print("Fuzzy rules that fired:" if fired else "No fuzzy rule fired strongly.")
    print("\n".join(fired))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    data = {n: load(n) for n in ("train", "val", "test")}
    for n, d in data.items():
        print(n, d.shape)
    print(data["train"][FUZZY_COLUMNS].describe())

    if RUN_TUNING:
        BEST = tune(data)
    print("\nHyperparameters used:", BEST)

    thr, fuzzy_res = evaluate_fuzzy_only(data)
    summaries = {"Fuzzy only": {k: (fuzzy_res[k], 0.0) for k in METRICS}}
    print()
    print_summary("Fuzzy only", summaries["Fuzzy only"], f"(threshold={thr:.2f})")

    best_models = {}
    for name, use_fuzzy in SYSTEMS.items():
        runs, best_models[name] = train_system(name, use_fuzzy, data)
        summaries[name] = summarize(runs)
        print()
        print_summary(name, summaries[name], f"(mean over {len(SEEDS)} seeds)")

    hybrid = best_models["Hybrid"]
    plot_loss(hybrid, f"{OUT}/loss_curve.png")
    plot_confusion(best_models, data["test"], f"{OUT}/confusion_matrix.png")
    plot_comparison(summaries, f"{OUT}/comparison.png")
    print(f"\nFigures saved in '{OUT}/': loss_curve.png, confusion_matrix.png, comparison.png")

    probs = hybrid.predict_proba(data["test"])
    for idx in (int(np.argmax(probs)), int(np.argmin(probs))):
        explain_customer(data["test"], idx, probs[idx], hybrid.threshold)

    hybrid.save("models/hybrid")
    loaded = HybridNeuroFuzzy.load("models/hybrid")
    same = np.array_equal(hybrid.predict(data["test"]), loaded.predict(data["test"]))
    print("\nLoaded model gives identical predictions:", same)

    with open(f"{OUT}/results.json", "w") as f:
        json.dump({"hyperparameters": BEST, "seeds": SEEDS, "summary": summaries}, f, indent=2)