#!/usr/bin/env python3

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from telegram import Update, User, Chat, Message
from telegram.ext import ContextTypes

from main import TelAIBot, start_command, help_command, faq_command, clear_command, handle_message
from config.bot_config import FAQ_DATABASE, MESSAGES


class TestTelAIBot:
    
    @pytest.fixture
    def bot(self):
        return TelAIBot()
    
    @pytest.fixture
    def mock_redis(self):
        with patch('main.redis_client') as mock_redis:
            yield mock_redis
    
    # Удалено: больше не используем openai_client напрямую
    
    def test_bot_initialization(self, bot):
        assert bot.conversation_history == {}
        assert bot.max_history_length == 10
    
    @pytest.mark.asyncio
    async def test_init_redis_success(self, bot):
        with patch('main.redis.from_url') as mock_redis_from_url:
            mock_client = AsyncMock()
            mock_client.ping = AsyncMock()
            mock_redis_from_url.return_value = mock_client
            
            await bot.init_redis()
            
            assert mock_redis_from_url.call_count >= 1
            mock_client.ping.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_init_redis_failure(self, bot):
        with patch('main.redis.from_url', side_effect=Exception("Connection failed")):
            await bot.init_redis()
    
    @pytest.mark.asyncio
    async def test_get_cached_response_with_redis(self, bot, mock_redis):
        mock_redis.get = AsyncMock(return_value=b"cached answer")
        
        result = await bot.get_cached_response("test question")
        
        assert result == "cached answer"
        mock_redis.get.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_get_cached_response_without_redis(self, bot):
        with patch('main.redis_client', None):
            result = await bot.get_cached_response("test question")
            assert result is None
    
    @pytest.mark.asyncio
    async def test_cache_response_with_redis(self, bot, mock_redis):
        mock_redis.setex = AsyncMock()
        await bot.cache_response("test question", "test answer")
        mock_redis.setex.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_cache_response_without_redis(self, bot):
        with patch('main.redis_client', None):
            await bot.cache_response("test question", "test answer")
    
    @pytest.mark.asyncio
    async def test_get_ai_response_success(self, bot):
        with patch('main.run_agent', new=AsyncMock(return_value="AI generated answer")):
            result = await bot.get_ai_response("test question", 123)
        
        assert result == "AI generated answer"
        assert 123 in bot.conversation_history
        assert len(bot.conversation_history[123]) == 2
    
    @pytest.mark.asyncio
    async def test_get_ai_response_failure(self, bot):
        with patch('main.run_agent', new=AsyncMock(side_effect=Exception("API Error"))):
            result = await bot.get_ai_response("test question", 123)
        
        assert "Извините, произошла ошибка" in result
    
    @pytest.mark.asyncio
    async def test_search_faq_found(self, bot):
        result = await bot.search_faq("Как работает бот")
        assert result is not None
        assert "AI-ассистент" in result
    
    @pytest.mark.asyncio
    async def test_search_faq_not_found(self, bot):
        result = await bot.search_faq("Случайный вопрос")
        assert result is None
    
    def test_conversation_history_limit(self, bot):
        user_id = 123
        bot.conversation_history[user_id] = []
        
        for i in range(25):
            bot.conversation_history[user_id].append(f"message {i}")
        
        assert len(bot.conversation_history[user_id]) <= bot.max_history_length * 2


class TestCommands:
    
    @pytest.fixture
    def mock_update(self):
        update = MagicMock(spec=Update)
        update.effective_user = MagicMock(spec=User)
        update.effective_user.first_name = "TestUser"
        update.effective_user.id = 123
        update.message = MagicMock(spec=Message)
        update.message.reply_text = AsyncMock()
        # effective_message используется в коде, замокаем его тоже
        update.effective_message = MagicMock(spec=Message)
        update.effective_message.reply_text = AsyncMock()
        return update
    
    @pytest.fixture
    def mock_context(self):
        context = MagicMock(spec=ContextTypes.DEFAULT_TYPE)
        context.bot.send_chat_action = AsyncMock()
        return context
    
    @pytest.mark.asyncio
    async def test_start_command(self, mock_update, mock_context):
        await start_command(mock_update, mock_context)
        
        mock_update.message.reply_text.assert_called_once()
        call_args = mock_update.message.reply_text.call_args[0][0]
        assert "Добро пожаловать в AnswerKit" in call_args
        assert "TestUser" in call_args
    
    @pytest.mark.asyncio
    async def test_help_command(self, mock_update, mock_context):
        await help_command(mock_update, mock_context)
        
        mock_update.message.reply_text.assert_called_once()
        call_args = mock_update.message.reply_text.call_args[0][0]
        assert "Справка по использованию AnswerKit" in call_args
    
    @pytest.mark.asyncio
    async def test_faq_command(self, mock_update, mock_context):
        await faq_command(mock_update, mock_context)
        
        mock_update.message.reply_text.assert_called_once()
        call_args = mock_update.message.reply_text.call_args[0][0]
        assert "Часто задаваемые вопросы" in call_args
    
    @pytest.mark.asyncio
    async def test_clear_command(self, mock_update, mock_context):
        bot = TelAIBot()
        bot.conversation_history[123] = ["test message"]
        
        await clear_command(mock_update, mock_context)
        
        mock_update.message.reply_text.assert_called_once()
        call_args = mock_update.message.reply_text.call_args[0][0]
        assert "История разговора очищена" in call_args


class TestMessageHandling:
    
    @pytest.fixture
    def mock_update(self):
        update = MagicMock(spec=Update)
        update.effective_user = MagicMock(spec=User)
        update.effective_user.id = 123
        update.effective_chat = MagicMock(spec=Chat)
        update.effective_chat.id = 456
        update.message = MagicMock(spec=Message)
        update.message.text = "test question"
        update.message.reply_text = AsyncMock()
        return update
    
    @pytest.fixture
    def mock_context(self):
        context = MagicMock(spec=ContextTypes.DEFAULT_TYPE)
        context.bot.send_chat_action = AsyncMock()
        return context
    
    @pytest.mark.asyncio
    async def test_handle_message_cached_response(self, mock_update, mock_context):
        with patch('main.bot.get_cached_response', return_value="cached answer"):
            await handle_message(mock_update, mock_context)
            
            mock_update.message.reply_text.assert_called_once()
            call_args = mock_update.message.reply_text.call_args[0][0]
            assert "Кэшированный ответ" in call_args
    
    @pytest.mark.asyncio
    async def test_handle_message_faq_response(self, mock_update, mock_context):
        with patch('main.bot.get_cached_response', return_value=None), \
             patch('main.bot.search_faq', return_value="faq answer"), \
             patch('main.bot.cache_response'):
            
            await handle_message(mock_update, mock_context)
            
            mock_update.message.reply_text.assert_called_once()
            call_args = mock_update.message.reply_text.call_args[0][0]
            assert "FAQ ответ" in call_args
    
    @pytest.mark.asyncio
    async def test_handle_message_ai_response(self, mock_update, mock_context):
        with patch('main.bot.get_cached_response', return_value=None), \
             patch('main.bot.search_faq', return_value=None), \
             patch('main.bot.get_ai_response', return_value="ai answer"), \
             patch('main.bot.cache_response'):
            await handle_message(mock_update, mock_context)
            
            mock_update.message.reply_text.assert_called_once()
            call_args = mock_update.message.reply_text.call_args[0][0]
            assert "AI ответ" in call_args

    @pytest.mark.asyncio
    async def test_rate_limit(self, mock_update, mock_context):
        from main import bot
        with patch('main.bot.get_cached_response', return_value=None), \
             patch('main.bot.search_faq', return_value=None):
            bot.rate_limiter = MagicMock()
            bot.rate_limiter.allow = AsyncMock(return_value=False)
            await handle_message(mock_update, mock_context)
            mock_update.message.reply_text.assert_called_once()
            args = mock_update.message.reply_text.call_args[0][0]
            assert "Слишком много запросов" in args
            
            bot.rate_limiter.allow = AsyncMock(return_value=True)
            mock_update.message.reply_text.reset_mock()
            with patch('main.bot.get_ai_response', return_value="ai answer"), \
                 patch('main.bot.cache_response'):
                await handle_message(mock_update, mock_context)
                mock_update.message.reply_text.assert_called_once()
                call_args = mock_update.message.reply_text.call_args[0][0]
                assert "AI ответ" in call_args

    @pytest.mark.asyncio
    async def test_no_cache_on_empty_answer(self, mock_update, mock_context):
        with patch('main.bot.get_cached_response', return_value=None), \
             patch('main.bot.search_faq', return_value=None), \
             patch('main.bot.get_ai_response', return_value="   "), \
             patch('main.bot.cache_response') as cache_mock:
            await handle_message(mock_update, mock_context)
            cache_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_prompt_too_long(self, mock_update, mock_context):
        with patch('main.bot.get_cached_response', return_value=None), \
             patch('config.bot_config.PROMPT_CONFIG', {"max_prompt_chars": 5}):
            mock_update.message.text = "123456"
            await handle_message(mock_update, mock_context)
            mock_update.message.reply_text.assert_called_once()
            call_args = mock_update.message.reply_text.call_args[0][0]
            assert "слишком длинное" in call_args


class TestConfiguration:
    
    def test_faq_database_structure(self):
        assert isinstance(FAQ_DATABASE, dict)
        assert len(FAQ_DATABASE) > 0
        
        for category, questions in FAQ_DATABASE.items():
            assert isinstance(questions, dict)
            assert len(questions) > 0
            
            for question, answer in questions.items():
                assert isinstance(question, str)
                assert isinstance(answer, str)
                assert len(question) > 0
                assert len(answer) > 0
    
    def test_messages_structure(self):
        assert isinstance(MESSAGES, dict)
        required_keys = ["welcome", "help", "error", "cleared", "cached", "faq", "ai"]
        
        for key in required_keys:
            assert key in MESSAGES
            assert isinstance(MESSAGES[key], str)
            assert len(MESSAGES[key]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
