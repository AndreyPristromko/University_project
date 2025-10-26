import logging
import speech_recognition
from pydub import AudioSegment

logger = logging.getLogger(__name__)


def ogg_to_wav(filename):
    try:
        new_filename = filename.rsplit('.ogg', 1)[0] + '.wav'
        audio = AudioSegment.from_file(filename)
        audio.export(new_filename, format='wav')
        return new_filename
    except Exception as e:
        logger.error('Не удалось конвертировать OGG в WAV: %s', e)
        return None


def mp4_to_wav(filename: str) -> str | None:
    try:
        new_filename = filename.rsplit('.mp4', 1)[0] + '.wav'
        audio = AudioSegment.from_file(filename, format='mp4')
        audio.export(new_filename, format='wav')
        return new_filename
    except Exception as e:
        logger.error('Не удалось извлечь аудио из MP4: %s', e)
        return None


def recognize_speech(wav_filename: str) -> str | None:
    recognizer = speech_recognition.Recognizer()
    try:
        with speech_recognition.AudioFile(wav_filename) as source:
            wav_audio = recognizer.record(source)
        text = recognizer.recognize_google(wav_audio, language='ru-RU')
        return text
    except speech_recognition.UnknownValueError:
        logger.info('Речь не распознана (пустой или шумный файл).')
        return None
    except speech_recognition.RequestError as e:
        logger.error('Ошибка сервиса распознавания: %s', e)
        return None
