# Конфигурация NLP-моделей
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

# Вес дизлайков при построении профиля пользователя
# 0.0 - игнорировать дизлайки
# 1.0 - дизлайки весят столько же, сколько лайки
DISLIKE_WEIGHT = 0.3