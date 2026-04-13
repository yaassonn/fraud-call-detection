# Распознавание мошеннических разговоров

Проект решает задачу бинарной классификации телефонных разговоров:

- `0` — разговор мошеннический
- `1` — разговор не мошеннический

Итоговый пайплайн:

```text
WAV -> Vosk ASR -> text -> TF-IDF + manual fraud features -> Logistic Regression -> label
```

## Коротко о решении

- **ASR:** `vosk-model-ru-0.42`
- **Classifier:** `Logistic Regression`
- **Признаки:** `TF-IDF + ручные признаки мошеннических сценариев`
- **Финальный файл:** `submission_semicolon.csv`

## Что важно по условию

По условию задания участнику предоставляется только выборка `samples`.

Официальная тестовая выборка для итоговой оценки качества не предоставляется, поэтому качество модели оценивалось на `samples` с помощью **5-fold stratified cross-validation**.

Папка `test` в репозитории использовалась для технической проверки полного пайплайна и формирования CSV нужного формата.

## Результаты

Финальная модель на `vosk-model-ru-0.42` показала:

- **Mean accuracy:** `0.8750`
- **Mean F1 macro:** `0.8705`
- **Mean F1 fraud0:** `0.8806`

Сравнение моделей:

| Model | Accuracy | F1 fraud0 | F1 macro |
|---|---:|---:|---:|
| Logistic Regression | 0.8750 | 0.8806 | 0.8705 |
| Random Forest | 0.8500 | 0.8661 | 0.8365 |

Итоговый выбор — **Logistic Regression**.

## Проверка времени

Требование задания: обработка одной записи должна занимать не более **3 минут**.

По замерам:

- **Mean time:** `67.77 sec`
- **Max time:** `153.33 sec`
- **Files > 180 sec:** `0`

Следовательно, ограничение по времени выполняется.

## Основные файлы

- `main.py` — финальный пайплайн
- `make_train_transcripts_big.py` — построение `train_transcripts_big042.csv`
- `compare_models.py` — сравнение моделей
- `benchmark_runtime.py` — замер времени
- `submission_semicolon.csv` — основной submission
- `report.tex` — пояснительная записка в LaTeX

## Запуск

Установка зависимостей:

```bash
pip install vosk pandas numpy scipy scikit-learn matplotlib
```

Построить train transcripts:

```bash
python .\make_train_transcripts_big.py
```

Сформировать submission:

```bash
python .\main.py
```

Сравнить модели:

```bash
python .\compare_models.py
```

Проверить время обработки:

```bash
python .\benchmark_runtime.py
```

## Формат результата

Основной итоговый файл:

```text
submission_semicolon.csv
```

Формат строк:

```text
file_name;label
out_a_141.wav;0
```

## Отчёт

Подробное описание решения приведено в файле `report.pdf`.
