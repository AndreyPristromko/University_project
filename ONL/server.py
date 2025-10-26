from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ONL.classifier import TextClassifier
import os
import tempfile
from fastapi import File, UploadFile
import asyncio

import sys
import logging
logging.basicConfig(level=logging.INFO)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
reviewtone_src = os.path.join(project_root, 'reviewtone', 'src')
if os.path.isdir(reviewtone_src) and reviewtone_src not in sys.path:
    sys.path.insert(0, reviewtone_src)
try:
    from audio_to_text import ogg_to_wav, mp4_to_wav, recognize_speech
except Exception as e:
    raise RuntimeError(
        f"Не удалось импортировать модуль ASR (audio_to_text). Убедитесь, что "
        f"файл reviewtone/src/audio_to_text.py присутствует и корректен: {e}"
    )

app = FastAPI(title="API текстовой классификации")

MODEL_PATH = os.getenv("SKLEARN_MODEL_PATH", "ONL/svm_clf.pkl")
VECTORIZER_PATH = os.getenv("SKLEARN_VECTORIZER_PATH", "ONL/tfidf_vectorizer.pkl")

try:
    classifier = TextClassifier(model_path=MODEL_PATH, vectorizer_path=VECTORIZER_PATH)
except Exception as e:
    classifier = None
    init_error = str(e)
else:
    init_error = None
if classifier is None:
    logging.warning('Классификатор не загружен: %s', init_error)
else:
    logging.info('Классификатор успешно загружен')

class TextRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request: TextRequest):
    if classifier is None:
        raise HTTPException(status_code=503, detail="Классификатор пока не готов. Попробуйте позже.")
    try:
        result = classifier.predict(request.text)
        return {"prediction": result[0]}
    except Exception as e:
        logging.exception('Ошибка при предсказании: %s', e)
        raise HTTPException(status_code=500, detail="Произошла внутренняя ошибка при классификации")


@app.post("/predict-audio")
async def predict_audio(file: UploadFile = File(...)):
    tmp_path = None
    wav_path = None
    try:
        suffix = os.path.splitext(file.filename)[1] or ".ogg"
        with tempfile.NamedTemporaryFile(prefix="upload_", suffix=suffix, delete=False) as tf:
            tmp_path = tf.name
            content = await file.read()
            tf.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Не удалось сохранить файл: {e}")
    try:
        if tmp_path.lower().endswith('.ogg') or tmp_path.lower().endswith('.oga'):
            wav_path = ogg_to_wav(tmp_path)
        elif tmp_path.lower().endswith('.mp4') or tmp_path.lower().endswith('.m4a'):
            wav_path = mp4_to_wav(tmp_path)
        else:
            wav_path = ogg_to_wav(tmp_path) or mp4_to_wav(tmp_path)

        if not wav_path:
            raise HTTPException(status_code=400, detail="Не удалось преобразовать аудио. Попробуйте другой формат.")

        text = await asyncio.to_thread(recognize_speech, wav_path)

        if not text:
            return {"text": None, "prediction": None, "label_name": None, "detail": "Речь не распознана."}

        result = {"text": text}

        if classifier is None:
            result.update({"prediction": None, "label_name": None, "detail": "Классификатор не загружен."})
            return result

        try:
            pred = classifier.predict(text)
            prediction = pred[0] if isinstance(pred, (list, tuple)) else pred
            label_name = classifier.rev_label_map.get(prediction)
            result.update({"prediction": prediction, "label_name": label_name})
            return result
        except Exception as e:
            logging.exception('Ошибка при классификации: %s', e)
            return {"text": text, "prediction": None, "label_name": None, "detail": "Ошибка при классификации."}

    finally:
        try:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)
        except Exception:
            pass
        try:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
