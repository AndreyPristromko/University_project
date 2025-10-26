Файлы и за что они отвечают
- `reviewtone/src/bot.py` — Телеграм‑бот. Скачивает голосовые сообщения и отправляет файл на сервер `/predict-audio`. Запуск: `python reviewtone/src/bot.py`.
- `reviewtone/src/audio_to_text.py` — маленькие функции: конвертация (ogg/mp4 → wav) и `recognize_speech(wav_filename)` (использует `speech_recognition`). Возвращает строку или `None`.
- `ONL/server.py` — FastAPI сервер. Эндпоинты:
  - `POST /predict` принимает JSON `{ "text": "..." }` и возвращает prediction (если модель загружена).
  - `POST /predict-audio` принимает файл `file`, делает ASR и, при наличии модели, классификацию. Возвращает JSON `{ "text": ..., "prediction": ..., "label_name": ..., "detail": ... }`.
- `ONL/classifier.py` — обёртка вокруг joblib‑модели + векторизатора. Если вы положите файлы модели, сервер будет их загружать при старте.
- `requirements.txt` — список пакетов для запуска текущего кода.
- `.env.example` — примеры переменных окружения.

Что нужно установить
- Python 3.10+.
- Установите зависимости:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```
- Установите FFmpeg и добавьте `ffmpeg.exe` в PATH (pydub его использует).

Как получить токен бота (если нет)
- В Telegram найдите бота `@BotFather`.
- Отправьте `/newbot` и следуйте инструкциям — в конце он даст токен вида `12345:ABC...`.
- Скопируйте этот токен и вставьте в переменную окружения `TELEGRAM_BOT_TOKEN`.

Переменные окружения (минимум)
- `TELEGRAM_BOT_TOKEN` — токен от BotFather.
- `SERVER_HOST` — адрес сервера (по умолчанию `127.0.0.1`).
- `SERVER_PORT` — порт (по умолчанию `8000`).
- `SKLEARN_MODEL_PATH`, `SKLEARN_VECTORIZER_PATH` — опционально, если у вас есть `.pkl` модели.

Как запускать
1) Сервер (в корне `unified_project`):
```powershell
uvicorn ONL.server:app --host 0.0.0.0 --port 8000 --reload
```

2) Бот (отдельный терминал):

- Убедитесь, что в вашем `.env` (или в переменных окружения) задан `TELEGRAM_BOT_TOKEN`.
- Запустите бота:
```powershell
python reviewtone/src/bot.py
```

Если хотите временно задать переменную в текущей сессии PowerShell, выполните отдельно:
```powershell
$env:TELEGRAM_BOT_TOKEN = "<ваш_токен>"
python reviewtone/src/bot.py
```

3) Быстрая проверка сервера (curl):
```powershell
curl -F "file=@C:\path\to\sample.ogg" http://127.0.0.1:8000/predict-audio
```

Про модели
- В проекте нет сохранённых `.pkl` моделей. Если у вас есть готовые `svm_clf.pkl` и `tfidf_vectorizer.pkl`, положите их в `ONL/` или укажите пути через `SKLEARN_MODEL_PATH` и `SKLEARN_VECTORIZER_PATH`.

