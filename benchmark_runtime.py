from pathlib import Path
import time
import wave

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from vosk import Model

from main import (
    TRAIN_CSV,
    TEST_DIR,
    MODEL_PATH,
    get_wav_files_recursive,
    transcribe_wav,
    extract_manual_features,
)


RUNTIME_REPORT_CSV = Path("runtime_report.csv")


def get_audio_duration_sec(file_path: Path) -> float:
    with wave.open(str(file_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def train_classifier():
    df = pd.read_csv(TRAIN_CSV)
    df["text"] = df["text"].fillna("").astype(str)

    X_train = df["text"]
    y_train = df["label"]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)

    X_train_manual = np.array(
        [extract_manual_features(text) for text in X_train],
        dtype=float
    )
    X_train_manual_sparse = csr_matrix(X_train_manual)

    X_train_all = hstack([X_train_tfidf, X_train_manual_sparse])

    clf = LogisticRegression(
        max_iter=3000,
        random_state=42
    )
    clf.fit(X_train_all, y_train)

    return vectorizer, clf


def predict_one(text: str, vectorizer, clf) -> int:
    X_text_tfidf = vectorizer.transform([text])

    X_manual = np.array([extract_manual_features(text)], dtype=float)
    X_manual_sparse = csr_matrix(X_manual)

    X_all = hstack([X_text_tfidf, X_manual_sparse])

    pred = clf.predict(X_all)[0]
    return int(pred)


def main():
    if not TRAIN_CSV.exists():
        print(f"File not found: {TRAIN_CSV}")
        return

    if not MODEL_PATH.exists():
        print(f"Model folder not found: {MODEL_PATH}")
        return

    print("BENCHMARK SETUP")
    print("-" * 40)

    setup_start = time.perf_counter()

    print("Training classifier on full train...")
    vectorizer, clf = train_classifier()

    print("Loading ASR model...")
    asr_model = Model(str(MODEL_PATH))

    setup_time = time.perf_counter() - setup_start
    print(f"Setup time: {setup_time:.2f} sec")

    test_files = get_wav_files_recursive(TEST_DIR)
    if not test_files:
        print("No test files found.")
        return

    print("\nMEASURING PER-FILE RUNTIME")
    print("-" * 40)

    rows = []

    for i, file_path in enumerate(test_files, start=1):
        duration_sec = get_audio_duration_sec(file_path)

        start_time = time.perf_counter()

        text = transcribe_wav(file_path, asr_model)
        pred = predict_one(text, vectorizer, clf)

        elapsed_sec = time.perf_counter() - start_time
        rtf = elapsed_sec / duration_sec if duration_sec > 0 else float("nan")

        print(
            f"[{i}/{len(test_files)}] {file_path.name} | "
            f"time={elapsed_sec:.2f} sec | "
            f"audio={duration_sec:.2f} sec | "
            f"RTF={rtf:.3f} | pred={pred}"
        )

        rows.append({
            "file_name": file_path.name,
            "audio_duration_sec": duration_sec,
            "processing_time_sec": elapsed_sec,
            "rtf": rtf,
            "predicted_label": pred,
        })

    report_df = pd.DataFrame(rows)
    report_df.to_csv(RUNTIME_REPORT_CSV, index=False, encoding="utf-8", sep=";")

    times = report_df["processing_time_sec"]
    first_file_total_with_setup = setup_time + float(times.iloc[0])

    print("\nRUNTIME SUMMARY")
    print("-" * 40)
    print(f"Files measured: {len(report_df)}")
    print(f"Min time:   {times.min():.2f} sec")
    print(f"Mean time:  {times.mean():.2f} sec")
    print(f"Median:     {times.median():.2f} sec")
    print(f"Max time:   {times.max():.2f} sec")
    print(f"P95 time:   {times.quantile(0.95):.2f} sec")
    print(f"Files > 180 sec: {(times > 180).sum()}")

    print("\nCONSERVATIVE CHECK")
    print("-" * 40)
    print(f"Setup time only: {setup_time:.2f} sec")
    print(f"First file time with setup included: {first_file_total_with_setup:.2f} sec")

    print(f"\nSaved: {RUNTIME_REPORT_CSV.name}")


if __name__ == "__main__":
    main()