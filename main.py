#!/usr/bin/env python3

import os
import logging
import asyncio
from typing import Dict, Any

import redis.asyncio as redis
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, filters, ContextTypes
from telegram.error import BadRequest
from openai import AsyncOpenAI
from dotenv import load_dotenv
import string # Import string module for punctuation
from agent.graph import run_agent
from agent.memory import ConversationMemory, TaskStore
from agent.limiter import RateLimiter
from agent.faq_store import FAQStore

load_dotenv()

os.makedirs('logs', exist_ok=True)

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO,
    handlers=[
        logging.FileHandler('logs/bot.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

redis_client = None

from config.bot_config import (
    FAQ_DATABASE, MESSAGES, SYSTEM_PROMPT, 
    BOT_CONFIG, REDIS_CONFIG, TELEGRAM_CONFIG,
    LLM_PROVIDER, OPENAI_CONFIG, GROQ_CONFIG
)

openai_client = AsyncOpenAI(
    api_key=OPENAI_CONFIG["api_key"],
    timeout=OPENAI_CONFIG.get("timeout", 30)
)

class BoundedList(list):
    def __init__(self, limit: int, *args):
        super().__init__(*args)
        self._limit = limit
        if len(self) > self._limit * 2:
            del self[:-self._limit * 2]

    def append(self, item):
        super().append(item)
        if len(self) > self._limit * 2:
            del self[:-self._limit * 2]


class BoundedHistory(dict):
    def __init__(self, limit: int):
        super().__init__()
        self._limit = limit

    def __setitem__(self, key, value):
        if not isinstance(value, list):
            value = [value]
        bl = BoundedList(self._limit)
        bl.extend(value[-self._limit * 2:])
        return super().__setitem__(key, bl)


class TelAIBot:
    def __init__(self):
        self.max_history_length = BOT_CONFIG["max_history_length"]
        self.conversation_history: Dict[int, list] = BoundedHistory(self.max_history_length)
        self.memory: ConversationMemory | None = None
        self.task_store: TaskStore | None = None
        self.rate_limiter: RateLimiter | None = None
        self.faq_store: FAQStore | None = None
        
    async def init_redis(self):
        global redis_client
        try:
            redis_url = REDIS_CONFIG["url"]
            redis_client = redis.from_url(redis_url)
            await redis_client.ping()
            logger.info("Redis подключен успешно")
        except Exception as e:
            logger.warning(f"Redis недоступен: {e}")
            redis_client = None
        # Инициализация памяти и лимитера
        from config.bot_config import MEMORY_CONFIG, RATE_LIMIT_CONFIG
        self.memory = ConversationMemory(
            backend="postgres",
            postgres_url=MEMORY_CONFIG.get("postgres_url"),
            max_messages=MEMORY_CONFIG.get("max_messages", 100),
        )
        await self.memory.init_postgres()
        self.task_store = TaskStore(backend="postgres", postgres_url=MEMORY_CONFIG.get("postgres_url"))
        await self.task_store.init_postgres()
        self.rate_limiter = RateLimiter(
            requests_per_minute=RATE_LIMIT_CONFIG.get("requests_per_minute", 20),
            redis_client=redis_client,
        )
        self.faq_store = FAQStore(backend="postgres", postgres_url=MEMORY_CONFIG.get("postgres_url"))
        await self.faq_store.init_postgres()

    async def get_cached_response(self, question: str) -> str | None:
        if not redis_client:
            return None
        
        try:
            prefix = REDIS_CONFIG.get("prefix", "")
            cached = await redis_client.get(f"{prefix}faq:{question.lower()}")
            return cached.decode('utf-8') if cached else None
        except Exception as e:
            logger.error(f"Ошибка получения кэша: {e}")
            return None

    async def cache_response(self, question: str, answer: str):
        if not redis_client:
            return
        
        try:
            prefix = REDIS_CONFIG.get("prefix", "")
            await redis_client.setex(
                f"{prefix}faq:{question.lower()}",
                REDIS_CONFIG["default_ttl"],
                answer
            )
        except Exception as e:
            logger.error(f"Ошибка кэширования: {e}")

    async def get_ai_response(self, question: str, user_id: int) -> str:
        try:
            from config.bot_config import PROMPT_CONFIG
            k = PROMPT_CONFIG.get("max_history_messages", 8)
            if self.memory:
                history = await self.memory.get_recent(user_id, k)
                history = [h.split(":", 1)[1] if ":" in h else h for h in history]
            else:
                history = self.conversation_history.get(user_id, [])[-k:]
            task_summary = None
            if self.task_store:
                task_summary = await self.task_store.get_summary(user_id)
            answer = await run_agent(question=question, history=history, system_prompt=SYSTEM_PROMPT, task_summary=task_summary)
            
            if self.memory:
                await self.memory.add(user_id, "Пользователь", question)
                await self.memory.add(user_id, "Бот", answer)
            else:
                if user_id not in self.conversation_history:
                    self.conversation_history[user_id] = []
                self.conversation_history[user_id].append(f"Пользователь: {question}")
                self.conversation_history[user_id].append(f"Бот: {answer}")
                if len(self.conversation_history[user_id]) > self.max_history_length * 2:
                    self.conversation_history[user_id] = self.conversation_history[user_id][-self.max_history_length * 2:]
            
            return answer
            
        except Exception as e:
            logger.error(f"Ошибка AI API: {e}")
            return "🤖 Извините, произошла ошибка при обработке вашего запроса. Попробуйте позже."

    async def search_faq(self, question: str) -> str | None:
        question_lower = question.lower()
        
        for category, questions in FAQ_DATABASE.items():
            for faq_question, answer in questions.items():
                # Clean punctuation from faq question words
                faq_words = [word.strip(string.punctuation) for word in faq_question.lower().split()]
                if all(word in question_lower for word in faq_words if word):
                    return answer
        
        return None

bot = TelAIBot()

def _get_target_message(update: Update):
    if not update:
        return None
    msg = getattr(update, "message", None)
    if msg:
        return msg
    eff = getattr(update, "effective_message", None)
    if eff:
        return eff
    cq = getattr(update, "callback_query", None)
    if cq and getattr(cq, "message", None):
        return cq.message
    return None


async def _safe_reply(update: Update, text: str, parse_mode: str | None = None):
    target = _get_target_message(update)
    if not target:
        return
    try:
        await target.reply_text(text, parse_mode=parse_mode, disable_web_page_preview=True)
    except BadRequest as e:
        if "Can't parse entities" in str(e):
            await target.reply_text(text, disable_web_page_preview=True)
        else:
            raise


def _should_cache_answer(text: str) -> bool:
    if not text or not text.strip():
        return False
    lowered = text.lower()
    if "извините, произошла ошибка" in lowered:
        return False
    if "не удалось получить ответ" in lowered:
        return False
    return True


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    welcome_message = MESSAGES["welcome"].format(name=user.first_name)
    
    keyboard = [
        [InlineKeyboardButton("❓ Помощь", callback_data="help")],
        [InlineKeyboardButton("📚 FAQ", callback_data="faq")],
        [InlineKeyboardButton("🧹 Очистить историю", callback_data="clear")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    await _safe_reply(update, welcome_message, parse_mode=None)

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = MESSAGES["help"]
    if update.effective_user and update.effective_user.id in TELEGRAM_CONFIG.get("admins", set()):
        text += "\n\nАдмин-команды:\n/faq_add category|question|answer\n/faq_import (ответ на .xlsx файл)\n/task_set <резюме>\n/whoami\n/cacheclear"
    await _safe_reply(update, text, parse_mode='Markdown')

async def faq_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    faq_text = "📚 **Часто задаваемые вопросы:**\n\n"
    
    for category, questions in FAQ_DATABASE.items():
        faq_text += f"**{category.replace('_', ' ').title()}:**\n"
        for question, answer in questions.items():
            faq_text += f"• **{question}**\n{answer}\n\n"
    
    await _safe_reply(update, faq_text, parse_mode='Markdown')

async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if user_id in bot.conversation_history:
        del bot.conversation_history[user_id]
    
    await _safe_reply(update, MESSAGES["cleared"], parse_mode=None)


async def whoami_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    is_admin = uid in TELEGRAM_CONFIG.get("admins", set())
    await update.message.reply_text(f"ID: {uid}\nПрава: {'admin' if is_admin else 'user'}")


async def task_set_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id not in TELEGRAM_CONFIG.get("admins", set()):
        await update.message.reply_text("⛔ Недостаточно прав.")
        return
    user_id = update.effective_user.id
    text = getattr(update.message, "text", "") or ""
    parts = text.split(" ", 1)
    summary = parts[1].strip() if len(parts) > 1 else ""
    if not summary:
        await update.message.reply_text("Укажите резюме задачи после команды. Пример: /task_set краткое описание")
        return
    if bot.task_store:
        await bot.task_store.set_summary(user_id, summary)
        await update.message.reply_text("✅ Резюме задачи сохранено.")
    else:
        await update.message.reply_text("⚠️ Хранилище задач не инициализировано.")


async def task_get_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    target_user = update.effective_user.id
    if bot.task_store:
        summary = await bot.task_store.get_summary(target_user)
        if summary:
            await update.message.reply_text(f"📝 Текущее резюме задачи:\n\n{summary}")
        else:
            await update.message.reply_text("Пока нет сохранённого резюме задачи.")
    else:
        await update.message.reply_text("⚠️ Хранилище задач не инициализировано.")


async def faq_add_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id not in TELEGRAM_CONFIG.get("admins", set()):
        await update.message.reply_text("⛔ Недостаточно прав.")
        return
    if not bot.faq_store:
        await update.message.reply_text("⚠️ Хранилище FAQ не инициализировано.")
        return
    payload = (getattr(update.message, "text", "") or "").removeprefix("/faq_add").strip()
    if "|" not in payload:
        await update.message.reply_text("Использование: /faq_add category|question|answer")
        return
    try:
        category, question, answer = [p.strip() for p in payload.split("|", 3)[:3]]
    except Exception:
        await update.message.reply_text("Использование: /faq_add category|question|answer")
        return
    if not category or not question or not answer:
        await update.message.reply_text("Поля не должны быть пустыми")
        return
    from config.bot_config import BOT_CONFIG
    qmax = BOT_CONFIG.get("faq_max_question_len", 300)
    amax = BOT_CONFIG.get("faq_max_answer_len", 4000)
    question = question[:qmax]
    answer = answer[:amax]
    res = await bot.faq_store.add_or_update(category, question, answer, actor_id=str(update.effective_user.id))
    if res == "inserted":
        await update.message.reply_text("✅ FAQ добавлен.")
    elif res == "updated":
        await update.message.reply_text("✅ FAQ обновлён.")
    else:
        await update.message.reply_text("ℹ️ Без изменений.")


async def cache_clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id not in TELEGRAM_CONFIG.get("admins", set()):
        await update.message.reply_text("⛔ Недостаточно прав.")
        return
    
    if not redis_client:
        await update.message.reply_text("⚠️ Redis недоступен, кэш не используется.")
        return

    try:
        prefix = REDIS_CONFIG.get("prefix", "telai:")
        pattern = f"{prefix}faq:*"
        keys = await redis_client.keys(pattern)
        if keys:
            deleted_count = await redis_client.delete(*keys)
            await update.message.reply_text(f"🧹 Кэш очищен. Удалено ключей: {deleted_count}.")
        else:
            await update.message.reply_text("ℹ️ Кэш уже пуст.")
    except Exception as e:
        logger.error(f"Ошибка при очистке кэша: {e}")
        await update.message.reply_text("❌ Произошла ошибка при очистке кэша.")


async def faq_import_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id not in TELEGRAM_CONFIG.get("admins", set()):
        await update.message.reply_text("⛔ Недостаточно прав.")
        return
    if not bot.faq_store:
        await update.message.reply_text("⚠️ Хранилище FAQ не инициализировано.")
        return
    document = update.message.document
    if not document and getattr(update.message, "reply_to_message", None):
        document = update.message.reply_to_message.document
    if not document:
        await update.message.reply_text("Прикрепите Excel (.xlsx) к команде или ответьте командой /faq_import на сообщение с файлом. Требуются столбцы: category, question, answer")
        return
    if not document.file_name.lower().endswith(".xlsx"):
        await update.message.reply_text("Поддерживается только Excel .xlsx")
        return
    from config.bot_config import BOT_CONFIG
    max_mb = BOT_CONFIG.get("faq_import_max_file_mb", 5)
    if document.file_size and document.file_size > max_mb * 1024 * 1024:
        await update.message.reply_text(f"Файл слишком большой. Максимум {max_mb} МБ")
        return
    file = await document.get_file()
    file_path = os.path.join("/tmp", f"faq_{document.file_unique_id}.xlsx")
    await file.download_to_drive(file_path)
    try:
        import openpyxl
        wb = openpyxl.load_workbook(file_path)
        ws = wb.active
        header = [str(c.value).strip().lower() if c.value else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]
        required = ["category", "question", "answer"]
        if any(h not in header for h in required):
            await update.message.reply_text("Неверная структура файла. Должны быть столбцы: category, question, answer")
            return
        idx = {name: header.index(name) for name in required}
        rows = []
        max_rows = BOT_CONFIG.get("faq_import_max_rows", 1000)
        qmax = BOT_CONFIG.get("faq_max_question_len", 300)
        amax = BOT_CONFIG.get("faq_max_answer_len", 4000)
        for row in ws.iter_rows(min_row=2):
            category = str(row[idx["category"]].value or "").strip()
            question = str(row[idx["question"]].value or "").strip()
            answer = str(row[idx["answer"]].value or "").strip()
            if category and question and answer:
                rows.append((category, question[:qmax], answer[:amax]))
            if len(rows) >= max_rows:
                break
        ins, upd, skip = await bot.faq_store.bulk_upsert(rows)
        await update.message.reply_text(f"✅ Импорт: добавлено {ins}, обновлено {upd}, без изменений {skip}")
    finally:
        try:
            os.remove(file_path)
        except Exception:
            pass

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    message_text = getattr(update.message, "text", None)
    if not message_text:
        await _safe_reply(update, "Пожалуйста, отправьте текстовое сообщение.")
        return
    
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    if bot.rate_limiter and not await bot.rate_limiter.allow(user.id):
        await update.message.reply_text("⏳ Слишком много запросов. Попробуйте позже.")
        return
    from config.bot_config import PROMPT_CONFIG
    max_chars = PROMPT_CONFIG.get("max_prompt_chars", 4000)
    if len(message_text or "") > max_chars:
        await update.message.reply_text("✂️ Сообщение слишком длинное. Сократите, пожалуйста.")
        return
    
    cached_answer = await bot.get_cached_response(message_text)
    if cached_answer:
        await _safe_reply(update, MESSAGES["cached"].format(answer=cached_answer), parse_mode='Markdown')
        return
    
    faq_answer = None
    if bot.faq_store:
        faq_answer = await bot.faq_store.find_answer(message_text)
        if not faq_answer:
            faq_answer = await bot.search_faq(message_text)
    else:
        faq_answer = await bot.search_faq(message_text)
    if faq_answer:
        await _safe_reply(update, MESSAGES["faq"].format(answer=faq_answer), parse_mode='Markdown')
        if _should_cache_answer(faq_answer):
            await bot.cache_response(message_text, faq_answer)
        return
    
    ai_response = await bot.get_ai_response(message_text, user.id)
    
    if _should_cache_answer(ai_response):
        await bot.cache_response(message_text, ai_response)
    await _safe_reply(update, MESSAGES["ai"].format(answer=ai_response), parse_mode='Markdown')
    try:
        from config.bot_config import BOT_CONFIG
        threshold = BOT_CONFIG.get("max_history_length", 10)
        if bot.memory and bot.task_store:
            async def _summarize(text: str) -> str:
                from langchain_openai import ChatOpenAI
                from langchain_core.messages import SystemMessage, HumanMessage
                llm = ChatOpenAI(model=OPENAI_CONFIG["model"], temperature=0)
                sys = "Суммаризируй диалог в виде краткого резюме. Без воды, только факты, цели и ключевые детали."
                res = await llm.ainvoke([SystemMessage(content=sys), HumanMessage(content=text)])
                return getattr(res, "content", "") or ""
            await bot.memory.summarize_if_needed(user.id, threshold, bot.task_store, _summarize)
    except Exception:
        pass

async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    
    if query.data == "help":
        await help_command(update, context)
    elif query.data == "faq":
        await faq_command(update, context)
    elif query.data == "clear":
        await clear_command(update, context)

async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    logger.error(f"Ошибка: {context.error}")
    if update:
        await _safe_reply(update, MESSAGES["error"], parse_mode=None)

async def _post_init(_: Application):
    await bot.init_redis()

def main():
    token = TELEGRAM_CONFIG["token"]
    if not token:
        logger.error("TELEGRAM_TOKEN не найден в переменных окружения!")
        return
    
    provider_ok = False
    if LLM_PROVIDER == "groq" and GROQ_CONFIG["api_key"]:
        provider_ok = True
    elif LLM_PROVIDER == "openai" and OPENAI_CONFIG["api_key"]:
        provider_ok = True

    if not provider_ok:
        logger.error(f"API ключ для провайдера '{LLM_PROVIDER}' не найден. Проверьте OPENAI_API_KEY или GROQ_API_KEY в .env")
        return
    
    application = (
        Application.builder()
        .token(token)
        .post_init(_post_init)
        .build()
    )
    
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("faq", faq_command))
    application.add_handler(CommandHandler("clear", clear_command))
    application.add_handler(CommandHandler("task_set", task_set_command))
    application.add_handler(CommandHandler("task_get", task_get_command))
    application.add_handler(CommandHandler("faq_add", faq_add_command))
    application.add_handler(CommandHandler("faq_import", faq_import_command))
    application.add_handler(CommandHandler("whoami", whoami_command))
    application.add_handler(CommandHandler("cacheclear", cache_clear_command))
    application.add_handler(CallbackQueryHandler(handle_callback))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_error_handler(error_handler)
    
    logger.info("Запуск AnswerKit бота...")
    application.run_polling(drop_pending_updates=TELEGRAM_CONFIG["drop_pending_updates"])

if __name__ == "__main__":
    main()
