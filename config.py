# Конфигурация NLP-моделей
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

# Модель для LLM-обогащения (извлечение дат, категорий и т.д.)
#LLM_MODEL_NAME = 'deepseek-r1:7b'
LLM_MODEL_NAME = "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"

# Вес дизлайков при построении профиля пользователя
# 0.0 - игнорировать дизлайки
# 1.0 - дизлайки весят столько же, сколько лайки
DISLIKE_WEIGHT = 0.3


