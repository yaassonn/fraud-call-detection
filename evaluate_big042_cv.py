from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from main import extract_manual_features


TRAIN_CSV = Path("train_transcripts_big042.csv")


def build_features(train_texts, valid_texts):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000
    )

    X_train_tfidf = vectorizer.fit_transform(train_texts)
    X_valid_tfidf = vectorizer.transform(valid_texts)

    X_train_manual = np.array(
        [extract_manual_features(text) for text in train_texts],
        dtype=float
    )
    X_valid_manual = np.array(
        [extract_manual_features(text) for text in valid_texts],
        dtype=float
    )

    X_train_manual_sparse = csr_matrix(X_train_manual)
    X_valid_manual_sparse = csr_matrix(X_valid_manual)

    X_train_all = hstack([X_train_tfidf, X_train_manual_sparse])
    X_valid_all = hstack([X_valid_tfidf, X_valid_manual_sparse])

    return X_train_all, X_valid_all


def main():
    if not TRAIN_CSV.exists():
        print(f"File not found: {TRAIN_CSV}")
        return

    df = pd.read_csv(TRAIN_CSV)
    df["text"] = df["text"].fillna("").astype(str)

    X = df["text"].reset_index(drop=True)
    y = df["label"].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accuracies = []
    f1_macros = []
    f1_fraud = []

    all_true = []
    all_pred = []

    print("5-FOLD CROSS-VALIDATION FOR BIG042")
    print("-" * 40)

    for fold_idx, (train_idx, valid_idx) in enumerate(skf.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        X_train_all, X_valid_all = build_features(X_train, X_valid)

        model = LogisticRegression(
            max_iter=3000,
            random_state=42
        )

        model.fit(X_train_all, y_train)
        y_pred = model.predict(X_valid_all)

        acc = accuracy_score(y_valid, y_pred)
        f1_macro = f1_score(y_valid, y_pred, average="macro")
        f1_fraud_class0 = f1_score(y_valid, y_pred, pos_label=0)

        accuracies.append(acc)
        f1_macros.append(f1_macro)
        f1_fraud.append(f1_fraud_class0)

        all_true.extend(y_valid.tolist())
        all_pred.extend(y_pred.tolist())

        print(f"Fold {fold_idx}")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  F1 macro:  {f1_macro:.4f}")
        print(f"  F1 fraud0: {f1_fraud_class0:.4f}")
        print()

    print("MEAN METRICS")
    print("-" * 40)
    print(f"Mean accuracy:  {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
    print(f"Mean F1 macro:  {np.mean(f1_macros):.4f} ± {np.std(f1_macros):.4f}")
    print(f"Mean F1 fraud0: {np.mean(f1_fraud):.4f} ± {np.std(f1_fraud):.4f}")

    print("\nOVERALL REPORT")
    print("-" * 40)
    print(classification_report(all_true, all_pred, digits=4))

    print("OVERALL CONFUSION MATRIX")
    print(confusion_matrix(all_true, all_pred))


if __name__ == "__main__":
    main()