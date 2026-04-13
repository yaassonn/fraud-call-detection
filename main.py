from pathlib import Path
from typing import List
import json
import re
import wave

import numpy as np
import pandas as pd
from vosk import Model, KaldiRecognizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix


BASE_DIR = Path(".")
TRAIN_CSV = BASE_DIR / "train_transcripts_big042.csv"
TEST_DIR = BASE_DIR / "test"
MODEL_PATH = BASE_DIR / "vosk-model-ru-0.42"

TEST_TRANSCRIPTS_CSV = BASE_DIR / "test_transcripts.csv"


BANK_WORDS = [
    "банк", "банка", "банке", "банковский", "банковская", "банковские",
    "сбер", "сбербанк", "втб", "тинькофф", "альфа", "альфабанк", "альфа банк",
    "газпромбанк", "открытие", "райффайзен", "совкомбанк",
    "карта", "карты", "карте", "карточка",
    "счет", "счёт", "счета", "счёта", "счету", "счёту",
    "лицевой счет", "лицевой счёт",
    "единый счет", "единый счёт",
    "резервный счет", "резервный счёт",
    "безопасный счет", "безопасный счёт",
    "ячейка", "банковская ячейка",
    "вклад", "депозит",
    "кредит", "кредита", "кредитный",
    "заявка", "заявка на кредит",
    "кредитный договор",
    "деньги", "средства", "денежные средства",
    "перевод", "перевода", "перевести",
    "списание", "списание средств",
    "операция", "операции", "транзакция", "платеж", "платёж",
    "баланс", "остаток", "лимит",
    "реквизиты", "номер карты", "данные карты"
]

POLICE_WORDS = [
    "мвд", "мвд россии",
    "полиция", "полиции", "полицейский",
    "следователь", "следственного", "следственный комитет",
    "прокуратура", "генеральная прокуратура",
    "служба безопасности", "отдел безопасности", "экономическая безопасность",
    "отдел экономической безопасности",
    "управление", "главное управление",
    "министерство внутренних дел",
    "уголовный", "уголовное дело", "уголовная ответственность",
    "дознание", "протокол",
    "фсб", "росфинмониторинг", "финмониторинг",
    "центробанк", "центральный банк",
    "госуслуги", "утечка данных", "персональные данные"
]

CODE_WORDS = [
    "код", "кода", "кодом",
    "смс", "sms",
    "сообщение", "сообщения",
    "код подтверждения", "код из смс",
    "подтвердить", "подтвердите", "подтверждение",
    "подтвердите операцию", "подтвердите заявку",
    "назовите код", "сообщите код", "продиктуйте код",
    "продиктуйте цифры", "назовите цифры",
    "цифры из смс", "код из сообщения",
    "одноразовый код", "секретный код",
    "кодовое слово", "пароль", "логин",
    "cvv", "cvc", "три цифры на обороте"
]

URGENCY_WORDS = [
    "срочно", "срочная", "срочно нужно",
    "немедленно", "незамедлительно",
    "быстро", "оперативно",
    "прямо сейчас", "сейчас же", "в данный момент",
    "немедленно переведите", "срочно подтвердите",
    "не кладите трубку", "не отключайтесь", "не прерывайте разговор",
    "нужно срочно", "в течение минуты", "в течение часа",
    "иначе", "иначе средства будут списаны",
    "иначе оформят кредит", "иначе будет поздно"
]

MONEY_WORDS = [
    "деньги", "средства", "денежные средства",
    "сумма", "рублей", "рубли", "тысяч", "миллион",
    "перевод", "перевести", "перевод средств",
    "списание", "списание средств",
    "счет", "счёт", "карта", "кредит", "заявка",
    "заявка на кредит", "оформлен кредит", "оформлена заявка",
    "операция", "транзакция", "подозрительная операция",
    "безопасный счет", "безопасный счёт",
    "резервный счет", "резервный счёт",
    "погашение", "задолженность", "долг",
    "страховой счет", "страховой счёт"
]

DATA_ACCESS_WORDS = [
    "паспорт", "паспортные данные",
    "снилс", "инн",
    "данные карты", "номер карты", "реквизиты",
    "личный кабинет", "вход в личный кабинет",
    "логин", "пароль",
    "доверенность", "электронная подпись",
    "подписание документов", "подписание договора",
    "доступ к аккаунту", "доступ к госуслугам",
    "персональные данные", "утечка данных"
]

INVESTMENT_WORDS = [
    "инвестиции", "инвестировать",
    "брокер", "брокерский счет", "брокерский счёт",
    "биржа", "акции", "облигации",
    "доход", "прибыль", "заработок",
    "аналитик", "финансовый аналитик",
    "торговая платформа", "счет для инвестиций", "счёт для инвестиций",
    "вывод средств", "пополнение счета", "пополнение счёта",
    "криптовалюта", "крипта", "биткоин", "binance"
]

RELATIVE_SCAM_WORDS = [
    "дтп", "авария", "больница", "операция",
    "родственник", "сын", "дочь", "мама", "папа", "внук",
    "попал в беду", "нужны деньги", "нужна помощь",
    "срочно перевести", "на лечение", "на операцию"
]

TRIGGER_PHRASES = [
    "сотрудник банка",
    "служба безопасности банка",
    "отдел безопасности банка",
    "безопасный счет",
    "безопасный счёт",
    "резервный счет",
    "резервный счёт",
    "на вас оформлен кредит",
    "на вас пытаются оформить кредит",
    "оформлена заявка на кредит",
    "подозрительная операция",
    "подозрительная активность",
    "по вашему счету зафиксирована подозрительная операция",
    "по вашему счёту зафиксирована подозрительная операция",
    "код из смс",
    "назовите код",
    "сообщите код",
    "продиктуйте код",
    "продиктуйте цифры из сообщения",
    "подтвердите операцию",
    "подтвердите заявку",
    "переведите деньги",
    "переведите средства",
    "переведите на безопасный счет",
    "переведите на безопасный счёт",
    "переведите на резервный счет",
    "переведите на резервный счёт",
    "не кладите трубку",
    "не отключайтесь",
    "нельзя прерывать разговор",
    "мвд",
    "министерство внутренних дел",
    "генеральная прокуратура",
    "следственный комитет",
    "росфинмониторинг",
    "центральный банк",
    "центробанк",
    "утечка персональных данных",
    "на ваше имя оформлена доверенность",
    "на ваш аккаунт госуслуг",
    "взлом личного кабинета",
    "подписание кредитного договора"
]


def get_wav_files_recursive(folder: Path):
    return sorted([f for f in folder.rglob("*.wav") if f.is_file()])


def normalize_text(text: str) -> str:
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_matches(text: str, patterns: List[str]) -> int:
    count = 0
    for pattern in patterns:
        if normalize_text(pattern) in text:
            count += 1
    return count


def extract_manual_features(text: str) -> List[float]:
    text = normalize_text(text)
    words = text.split()

    bank_count = count_matches(text, BANK_WORDS)
    police_count = count_matches(text, POLICE_WORDS)
    code_count = count_matches(text, CODE_WORDS)
    urgency_count = count_matches(text, URGENCY_WORDS)
    money_count = count_matches(text, MONEY_WORDS)
    data_access_count = count_matches(text, DATA_ACCESS_WORDS)
    investment_count = count_matches(text, INVESTMENT_WORDS)
    relative_scam_count = count_matches(text, RELATIVE_SCAM_WORDS)
    trigger_count = count_matches(text, TRIGGER_PHRASES)

    text_len_chars = len(text)
    text_len_words = len(words)

    has_bank = 1 if bank_count > 0 else 0
    has_police = 1 if police_count > 0 else 0
    has_code = 1 if code_count > 0 else 0
    has_urgency = 1 if urgency_count > 0 else 0
    has_money = 1 if money_count > 0 else 0
    has_data_access = 1 if data_access_count > 0 else 0
    has_investment = 1 if investment_count > 0 else 0
    has_relative_scam = 1 if relative_scam_count > 0 else 0
    has_trigger = 1 if trigger_count > 0 else 0

    return [
        bank_count,
        police_count,
        code_count,
        urgency_count,
        money_count,
        data_access_count,
        investment_count,
        relative_scam_count,
        trigger_count,
        text_len_chars,
        text_len_words,
        has_bank,
        has_police,
        has_code,
        has_urgency,
        has_money,
        has_data_access,
        has_investment,
        has_relative_scam,
        has_trigger,
    ]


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


def build_test_transcripts(model: Model) -> pd.DataFrame:
    test_files = get_wav_files_recursive(TEST_DIR)
    rows = []

    print("TRANSCRIBING TEST FILES")
    print("-" * 40)

    for i, file_path in enumerate(test_files, start=1):
        print(f"[{i}/{len(test_files)}] {file_path.name}")
        text = transcribe_wav(file_path, model)

        rows.append({
            "file_path": str(file_path),
            "file_name": file_path.name,
            "text": text
        })

    return pd.DataFrame(rows)


def build_feature_matrices(train_texts, test_texts):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000
    )

    X_train_tfidf = vectorizer.fit_transform(train_texts)
    X_test_tfidf = vectorizer.transform(test_texts)

    X_train_manual = np.array(
        [extract_manual_features(text) for text in train_texts],
        dtype=float
    )
    X_test_manual = np.array(
        [extract_manual_features(text) for text in test_texts],
        dtype=float
    )

    X_train_manual_sparse = csr_matrix(X_train_manual)
    X_test_manual_sparse = csr_matrix(X_test_manual)

    X_train_all = hstack([X_train_tfidf, X_train_manual_sparse])
    X_test_all = hstack([X_test_tfidf, X_test_manual_sparse])

    return X_train_all, X_test_all


def main():
    if not TRAIN_CSV.exists():
        print(f"File not found: {TRAIN_CSV}")
        return

    if not MODEL_PATH.exists():
        print(f"Model folder not found: {MODEL_PATH}")
        return

    print("Loading train data...")
    train_df = pd.read_csv(TRAIN_CSV)
    train_df["text"] = train_df["text"].fillna("").astype(str)
    print(f"Train rows: {len(train_df)}")

    print("Loading Vosk model...")
    asr_model = Model(str(MODEL_PATH))

    test_df = build_test_transcripts(asr_model)
    test_df["text"] = test_df["text"].fillna("").astype(str)

    test_df.to_csv(TEST_TRANSCRIPTS_CSV, index=False, encoding="utf-8")
    print(f"\nSaved: {TEST_TRANSCRIPTS_CSV.name}")

    X_train = train_df["text"]
    y_train = train_df["label"]
    X_test = test_df["text"]

    X_train_all, X_test_all = build_feature_matrices(X_train, X_test)

    clf = LogisticRegression(
        max_iter=3000,
        random_state=42
    )

    print("Training final hybrid model on full train...")
    clf.fit(X_train_all, y_train)

    print("Predicting test labels...")
    test_pred = clf.predict(X_test_all)

    submission_df = pd.DataFrame({
        "file_name": test_df["file_name"],
        "label": test_pred
    })

    submission_df.to_csv("submission_comma.csv", index=False, encoding="utf-8")
    submission_df.to_csv("submission_semicolon.csv", index=False, encoding="utf-8", sep=";")
    submission_df.to_csv("submission_no_header.csv", index=False, encoding="utf-8", sep=";", header=False)

    print("Saved: submission_comma.csv")
    print("Saved: submission_semicolon.csv")
    print("Saved: submission_no_header.csv")

    print("\nFirst 10 predictions:")
    print(submission_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()