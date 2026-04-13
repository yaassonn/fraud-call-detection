from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold

from main import extract_manual_features


TRAIN_CSV = Path("train_transcripts_big042.csv")

FOLD_METRICS_CSV = Path("fold_metrics.csv")
SUMMARY_METRICS_CSV = Path("metrics_summary.csv")
SUMMARY_METRICS_FLAT_CSV = Path("metrics_summary_flat.csv")

PLOT_MEAN_METRICS = Path("plot_mean_metrics.png")
PLOT_FOLD_METRICS = Path("plot_fold_metrics.png")
PLOT_CONFUSIONS = Path("plot_confusion_matrices.png")


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )

    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    return {
        "accuracy": acc,
        "precision_fraud0": precision[0],
        "recall_fraud0": recall[0],
        "f1_fraud0": f1[0],
        "precision_notfraud1": precision[1],
        "recall_notfraud1": recall[1],
        "f1_notfraud1": f1[1],
        "f1_macro": f1_macro,
    }


def build_manual_features(texts):
    return np.array([extract_manual_features(text) for text in texts], dtype=float)


def save_flat_summary(fold_df: pd.DataFrame):
    metric_cols = [
        "accuracy",
        "precision_fraud0",
        "recall_fraud0",
        "f1_fraud0",
        "precision_notfraud1",
        "recall_notfraud1",
        "f1_notfraud1",
        "f1_macro",
    ]

    rows = []
    for model_name, group in fold_df.groupby("model"):
        row = {"model": model_name}
        for col in metric_cols:
            row[f"{col}_mean"] = round(group[col].mean(), 4)
            row[f"{col}_std"] = round(group[col].std(), 4)
        rows.append(row)

    flat_df = pd.DataFrame(rows)
    flat_df.to_csv(SUMMARY_METRICS_FLAT_CSV, index=False, encoding="utf-8", sep=";")

    print("\nFLAT SUMMARY")
    print("-" * 60)
    print(flat_df.to_string(index=False))


def evaluate_models():
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"File not found: {TRAIN_CSV}")

    df = pd.read_csv(TRAIN_CSV)
    df["text"] = df["text"].fillna("").astype(str)

    X = df["text"].reset_index(drop=True)
    y = df["label"].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_rows = []

    all_true_lr = []
    all_pred_lr = []

    all_true_rf = []
    all_pred_rf = []

    print("MODEL COMPARISON: LOGISTIC REGRESSION vs RANDOM FOREST")
    print("-" * 60)

    for fold_idx, (train_idx, valid_idx) in enumerate(skf.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000
        )

        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_valid_tfidf = vectorizer.transform(X_valid)

        X_train_manual = build_manual_features(X_train)
        X_valid_manual = build_manual_features(X_valid)

        # Logistic Regression
        X_train_lr = hstack([X_train_tfidf, csr_matrix(X_train_manual)])
        X_valid_lr = hstack([X_valid_tfidf, csr_matrix(X_valid_manual)])

        lr_model = LogisticRegression(
            max_iter=3000,
            random_state=42
        )
        lr_model.fit(X_train_lr, y_train)
        y_pred_lr = lr_model.predict(X_valid_lr)

        lr_metrics = compute_metrics(y_valid, y_pred_lr)
        lr_metrics["fold"] = fold_idx
        lr_metrics["model"] = "LogisticRegression"
        fold_rows.append(lr_metrics)

        all_true_lr.extend(y_valid.tolist())
        all_pred_lr.extend(y_pred_lr.tolist())

        # Random Forest
        max_svd = min(X_train_tfidf.shape[0] - 1, X_train_tfidf.shape[1] - 1)
        n_components = max(2, min(20, max_svd))

        svd = TruncatedSVD(n_components=n_components, random_state=42)
        X_train_tfidf_reduced = svd.fit_transform(X_train_tfidf)
        X_valid_tfidf_reduced = svd.transform(X_valid_tfidf)

        X_train_rf = np.hstack([X_train_tfidf_reduced, X_train_manual])
        X_valid_rf = np.hstack([X_valid_tfidf_reduced, X_valid_manual])

        rf_model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=-1
        )
        rf_model.fit(X_train_rf, y_train)
        y_pred_rf = rf_model.predict(X_valid_rf)

        rf_metrics = compute_metrics(y_valid, y_pred_rf)
        rf_metrics["fold"] = fold_idx
        rf_metrics["model"] = "RandomForest"
        fold_rows.append(rf_metrics)

        all_true_rf.extend(y_valid.tolist())
        all_pred_rf.extend(y_pred_rf.tolist())

        print(f"Fold {fold_idx}")
        print(
            f"  LR  | acc={lr_metrics['accuracy']:.4f} | "
            f"f1_fraud0={lr_metrics['f1_fraud0']:.4f} | "
            f"f1_macro={lr_metrics['f1_macro']:.4f}"
        )
        print(
            f"  RF  | acc={rf_metrics['accuracy']:.4f} | "
            f"f1_fraud0={rf_metrics['f1_fraud0']:.4f} | "
            f"f1_macro={rf_metrics['f1_macro']:.4f}"
        )
        print()

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(FOLD_METRICS_CSV, index=False, encoding="utf-8")

    summary_df = (
        fold_df.groupby("model")[
            [
                "accuracy",
                "precision_fraud0",
                "recall_fraud0",
                "f1_fraud0",
                "f1_macro",
            ]
        ]
        .agg(["mean", "std"])
        .round(4)
    )
    summary_df.to_csv(SUMMARY_METRICS_CSV, encoding="utf-8")

    print("MEAN METRICS")
    print("-" * 60)
    print(summary_df)

    save_flat_summary(fold_df)

    cm_lr = confusion_matrix(all_true_lr, all_pred_lr, labels=[0, 1])
    cm_rf = confusion_matrix(all_true_rf, all_pred_rf, labels=[0, 1])

    plot_mean_metrics(fold_df)
    plot_fold_metrics(fold_df)
    plot_confusion_matrices(cm_lr, cm_rf)

    print("\nSaved files:")
    print(f"  {FOLD_METRICS_CSV.name}")
    print(f"  {SUMMARY_METRICS_CSV.name}")
    print(f"  {SUMMARY_METRICS_FLAT_CSV.name}")
    print(f"  {PLOT_MEAN_METRICS.name}")
    print(f"  {PLOT_FOLD_METRICS.name}")
    print(f"  {PLOT_CONFUSIONS.name}")


def plot_mean_metrics(fold_df: pd.DataFrame):
    metrics = ["accuracy", "precision_fraud0", "recall_fraud0", "f1_fraud0", "f1_macro"]

    grouped = fold_df.groupby("model")[metrics].mean()

    models = grouped.index.tolist()
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(x - width / 2, grouped.loc[models[0]].values, width, label=models[0])
    ax.bar(x + width / 2, grouped.loc[models[1]].values, width, label=models[1])

    ax.set_title("Mean metrics by model")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_MEAN_METRICS, dpi=150)
    plt.close()


def plot_fold_metrics(fold_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for model_name in fold_df["model"].unique():
        sub = fold_df[fold_df["model"] == model_name].sort_values("fold")
        axes[0].plot(sub["fold"], sub["accuracy"], marker="o", label=model_name)
        axes[1].plot(sub["fold"], sub["f1_fraud0"], marker="o", label=model_name)

    axes[0].set_title("Accuracy by fold")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("F1 fraud (class 0) by fold")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("F1 fraud0")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOT_FOLD_METRICS, dpi=150)
    plt.close()


def draw_confusion(ax, cm, title):
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_confusion_matrices(cm_lr, cm_rf):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    draw_confusion(axes[0], cm_lr, "Logistic Regression")
    draw_confusion(axes[1], cm_rf, "Random Forest")

    plt.tight_layout()
    plt.savefig(PLOT_CONFUSIONS, dpi=150)
    plt.close()


if __name__ == "__main__":
    evaluate_models()