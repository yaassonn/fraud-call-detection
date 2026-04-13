from pathlib import Path
import json
import wave
import pandas as pd

from vosk import Model, KaldiRecognizer


BASE_DIR = Path(".")
SAMPLES_DIR = BASE_DIR / "samples"
MODEL_PATH = BASE_DIR / "vosk-model-ru-0.42"
OUTPUT_CSV = BASE_DIR / "train_transcripts_big042.csv"

FRAUD_LABEL = 0
NON_FRAUD_LABEL = 1


def get_wav_files_recursive(folder: Path):
    return sorted([f for f in folder.rglob("*.wav") if f.is_file()])


def transcribe_wav(file_path: Path, model: Model) -> str:
    with wave.open(str(file_path), "rb") as wf:
        recognizer = KaldiRecognizer(model, wf.getframerate())
        recognizer.SetWords(True)

        parts = []

        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break

            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                parts.append(result.get("text", ""))

        final_result = json.loads(recognizer.FinalResult())
        parts.append(final_result.get("text", ""))

    return " ".join(part for part in parts if part).strip()


def build_train_dataframe(model: Model):
    rows = []

    fraud_files = get_wav_files_recursive(SAMPLES_DIR / "Fraud")
    for i, file_path in enumerate(fraud_files, start=1):
        print(f"[Fraud {i}/{len(fraud_files)}] {file_path.name}")
        text = transcribe_wav(file_path, model)
        rows.append({
            "file_path": str(file_path),
            "file_name": file_path.name,
            "label": FRAUD_LABEL,
            "text": text
        })

    notfraud_files = get_wav_files_recursive(SAMPLES_DIR / "NotFraud")
    for i, file_path in enumerate(notfraud_files, start=1):
        print(f"[NotFraud {i}/{len(notfraud_files)}] {file_path.name}")
        text = transcribe_wav(file_path, model)
        rows.append({
            "file_path": str(file_path),
            "file_name": file_path.name,
            "label": NON_FRAUD_LABEL,
            "text": text
        })

    return pd.DataFrame(rows)


def main():
    if not MODEL_PATH.exists():
        print(f"Model folder not found: {MODEL_PATH}")
        return

    print("Loading Vosk big model...")
    model = Model(str(MODEL_PATH))

    print("Building train transcripts with vosk-model-ru-0.42...")
    train_df = build_train_dataframe(model)

    train_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nSaved: {OUTPUT_CSV.name}")
    print(f"Rows: {len(train_df)}")

    print("\nFirst 5 rows:")
    print(train_df[['file_name', 'label', 'text']].head(5).to_string(index=False))


if __name__ == "__main__":
    main()