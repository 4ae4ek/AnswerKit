import os
from typing import Dict, Any
from dotenv import load_dotenv

load_dotenv()

# --- LLM Provider Configuration ---
# Choose your LLM provider: "openai" or "groq"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()


BOT_CONFIG = {
    "name": "AnswerKit",
    "version": "1.0.0",
    "description": "Telegram FAQ Bot с AI",
    "max_history_length": 10,
    "cache_ttl": 3600,
    "max_tokens": 500,
    "temperature": 0.7,
    "model": "gpt-3.5-turbo",
    "faq_import_max_rows": int(os.getenv("FAQ_IMPORT_MAX_ROWS", "1000")),
    "faq_import_max_file_mb": int(os.getenv("FAQ_IMPORT_MAX_FILE_MB", "5")),
    "faq_max_question_len": int(os.getenv("FAQ_MAX_QUESTION_LEN", "300")),
    "faq_max_answer_len": int(os.getenv("FAQ_MAX_ANSWER_LEN", "4000"))
}

SYSTEM_PROMPT = """Ты - полезный AI-ассистент в Telegram боте. Твои ответы должны быть:
1. Краткими и информативными
2. Дружелюбными и понятными
3. На русском языке
4. Структурированными (используй эмодзи и форматирование)
5. Практичными и полезными

Если вопрос неясен, попроси уточнить. Если не знаешь ответ, честно скажи об этом."""

FAQ_DATABASE = {
    "общие_вопросы": {
        "Как работает бот?": "Я - AI-ассистент, который может отвечать на ваши вопросы. Просто напишите мне любой вопрос!",
        "Какие команды доступны?": "Доступные команды:\n/start - Начать работу\n/help - Помощь\n/faq - Частые вопросы\n/clear - Очистить историю",
        "Как получить помощь?": "Используйте команду /help для получения справки или напишите мне ваш вопрос.",
        "На каких языках работает бот?": "Я понимаю и отвечаю на русском языке, но могу обрабатывать вопросы на других языках.",
        "Сколько стоит использование?": "Использование бота бесплатно для пользователей. Стоимость API запросов покрывается администратором."
    },
    "техническая_поддержка": {
        "Бот не отвечает": "Попробуйте перезапустить бота командой /start. Если проблема сохраняется, обратитесь к администратору.",
        "Ошибка подключения": "Проверьте ваше интернет-соединение и попробуйте снова.",
        "Медленные ответы": "AI-модель может обрабатывать запросы некоторое время. Пожалуйста, подождите.",
        "Ошибка API": "Произошла ошибка при обращении к AI сервису. Попробуйте позже или используйте /clear для сброса.",
        "Бот завис": "Используйте команду /clear для очистки истории разговора и попробуйте снова."
    },
    "функции_бота": {
        "Что умеет бот?": "Я могу:\n• Отвечать на вопросы используя AI\n• Помнить контекст разговора\n• Кэшировать частые ответы\n• Показывать FAQ\n• Работать с разными языками",
        "Как работает AI?": "Я использую OpenAI GPT для генерации ответов на ваши вопросы. Каждый ответ создается специально для вас.",
        "Что такое кэширование?": "Частые вопросы сохраняются в памяти для быстрых ответов. Это ускоряет работу бота.",
        "Как очистить историю?": "Используйте команду /clear для очистки истории разговора.",
        "Можно ли настроить бота?": "Настройки бота доступны только администратору. Обратитесь к нему с предложениями."
    }
}

MESSAGES = {
    "welcome": """
🤖 Добро пожаловать в AnswerKit, {name}!

Я - AI-ассистент, готовый помочь вам с любыми вопросами.

📋 Доступные команды:
/help - Справка и помощь
/faq - Часто задаваемые вопросы
/clear - Очистить историю разговора

💡 Просто напишите мне ваш вопрос, и я постараюсь на него ответить!
    """,
    
    "help": """
📚 **Справка по использованию AnswerKit**

🤖 **Как использовать:**
• Просто напишите любой вопрос
• Я отвечу используя AI
• Поддерживается контекст разговора

⚡ **Команды:**
/start - Начать работу с ботом
/help - Показать эту справку
/faq - Часто задаваемые вопросы
/clear - Очистить историю разговора

💡 **Советы:**
• Задавайте конкретные вопросы
• Можете спрашивать на любом языке
• История сохраняется для контекста

🔧 **Если что-то не работает:**
Используйте команду /clear для сброса истории
    """,
    
    "error": "❌ Произошла ошибка. Попробуйте позже или используйте /clear для сброса.",
    "cleared": "🧹 История разговора очищена!",
    "typing": "🤖 Обрабатываю ваш вопрос...",
    "cached": "💾 **Кэшированный ответ:**\n\n{answer}",
    "faq": "📚 **FAQ ответ:**\n\n{answer}",
    "ai": "🤖 **AI ответ:**\n\n{answer}"
}

LOGGING_CONFIG = {
    "level": os.getenv("LOG_LEVEL", "INFO"),
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": "logs/bot.log"
}

REDIS_CONFIG = {
    "url": os.getenv("REDIS_URL", "redis://localhost:6379"),
    "prefix": "telai:",
    "default_ttl": 3600
}

OPENAI_CONFIG = {
    "api_key": os.getenv("OPENAI_API_KEY"),
    "model": os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
    "temperature": float(os.getenv("OPENAI_TEMPERATURE", 0.7)),
    "timeout": int(os.getenv("OPENAI_TIMEOUT", 30)),
}

# --- Groq Configuration ---
GROQ_CONFIG = {
    "api_key": os.getenv("GROQ_API_KEY"),
    "model": os.getenv("GROQ_MODEL", "llama3-8b-8192"), # Recommended model
    "temperature": float(os.getenv("GROQ_TEMPERATURE", 0.7)),
}

TELEGRAM_CONFIG = {
    "token": os.getenv("TELEGRAM_TOKEN"),
    "allowed_updates": ["message", "callback_query"],
    "drop_pending_updates": True,
    "admins": set(int(x.strip()) for x in os.getenv("ADMIN_USER_IDS", "").split(",") if x.strip().isdigit())
}

# Память агента
MEMORY_CONFIG = {
    "postgres_url": os.getenv("DATABASE_URL"),
    "max_messages": int(os.getenv("MEMORY_MAX_MESSAGES", "100")),
    "retrieve_k": int(os.getenv("MEMORY_RETRIEVE_K", "10"))
}

# Рейт-лимит
RATE_LIMIT_CONFIG = {
    "requests_per_minute": int(os.getenv("REQUESTS_PER_MINUTE", "20"))
}

# Лимиты промпта
PROMPT_CONFIG = {
    "max_history_messages": int(os.getenv("MAX_HISTORY_MESSAGES", "8")),
    "max_prompt_chars": int(os.getenv("MAX_PROMPT_CHARS", "4000"))
}
