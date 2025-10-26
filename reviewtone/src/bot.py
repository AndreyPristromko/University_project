import os
import asyncio
import tempfile
from typing import Optional

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import requests
import logging
logging.basicConfig(level=logging.INFO)

SERVER_HOST = os.getenv('SERVER_HOST', '127.0.0.1')
SERVER_PORT = os.getenv('SERVER_PORT', '8000')


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "Привет! Отправь мне голосовое сообщение или видеокружочек (video note),\n"
        "и я верну расшифровку текста.\n\n"
        "Команды:\n"
        "/help — справка по использованию"
    )
    await update.message.reply_text(text)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "Отправьте голосовое сообщение (voice) или видеокружочек (video_note).\n"
        "Я скачиваю файл, извлекаю аудио (если нужно), распознаю речь и отправляю результат.\n"
        "Если что-то пойдёт не так — вы получите сообщение с подсказкой."
    )
    await update.message.reply_text(text)


async def download_file_and_get_local(file_id: str, context: ContextTypes.DEFAULT_TYPE, default_ext: str) -> Optional[str]:
    try:
        file = await context.bot.get_file(file_id)
        ext = os.path.splitext(file.file_path)[1] or default_ext
        with tempfile.NamedTemporaryFile(prefix="tg_", suffix=ext, delete=False) as tf:
            local_path = tf.name
        await file.download_to_drive(local_path)
        return local_path
    except Exception as e:
        logging.exception('Ошибка при скачивании файла: %s', e)
        return None


async def process_media_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    if not message:
        return

    media_type = None
    file_id = None
    if message.voice:
        media_type = 'voice'
        file_id = message.voice.file_id
    elif message.video_note:
        media_type = 'video_note'
        file_id = message.video_note.file_id
    else:
        return


    status_msg = await message.reply_text("Получил аудио, начинаю обработку — это может занять несколько секунд.")

    local_path = None
    try:
        default_ext = '.ogg' if media_type == 'voice' else '.mp4'
        local_path = await download_file_and_get_local(file_id, context, default_ext)
        if not local_path:
            await status_msg.edit_text("Не получилось скачать файл. Попробуйте ещё раз.")
            return

        server_url = f"http://{SERVER_HOST}:{SERVER_PORT}/predict-audio"

        def post_file(path):
            with open(path, 'rb') as f:
                files = {'file': (os.path.basename(path), f, 'application/octet-stream')}
                resp = requests.post(server_url, files=files, timeout=60)
                return resp

        try:
            resp = await asyncio.to_thread(post_file, local_path)
        except Exception as e:
            logging.exception('Ошибка при отправке файла на сервер: %s', e)
            await status_msg.edit_text('Не удалось связаться с сервером. Попробуйте позже.')
            return

        if resp.status_code != 200:
            logging.warning('Сервер вернул %s: %s', resp.status_code, resp.text)
            await status_msg.edit_text('Сервер вернул ошибку. Повторите попытку позже.')
            return

        data = resp.json()
        text = data.get('text')
        label = data.get('label_name') or data.get('prediction')
        detail = data.get('detail')

        if not text:
            msg = detail or 'Не удалось распознать речь в этом файле.'
            await status_msg.edit_text(msg)
            return

        reply = f"Распознано: {text}"
        if label is not None:
            reply += f"\nМетка: {label}"
        await status_msg.edit_text(reply)

    except Exception as e:
        logging.exception('Ошибка при обработке медиа: %s', e)
        try:
            await status_msg.edit_text('Произошла ошибка при обработке файла.')
        except Exception as e2:
            logging.exception('Не удалось обновить сообщение статуса: %s', e2)
    finally:
        try:
            if local_path and os.path.exists(local_path):
                os.remove(local_path)
        except Exception as e:
            logging.exception('Не удалось удалить временный файл: %s', e)


def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Не задана переменная окружения TELEGRAM_BOT_TOKEN")

    application = Application.builder().token(token).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))   
    application.add_handler(MessageHandler(filters.VOICE | filters.VIDEO_NOTE, process_media_message))

    application.run_polling()


if __name__ == "__main__":
    main()
