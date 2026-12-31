import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _env_vk_id(name: str) -> int:
    """VK ID из .env; пусто/ошибка → 0 с предупреждением, без падения."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        logger.warning("%s не задан в .env — используется 0", name)
        return 0
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s не является целым числом — используется 0", name)
        return 0
    if value <= 0:
        logger.warning("%s должен быть положительным — используется 0", name)
        return 0
    return value


# Конфигурация NLP-моделей
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

# Визуальные эмбеддинги афиш: CLIP, размерность 512.
# Текстовый embedding выше остаётся отдельным — пространства не смешиваем.
IMAGE_EMBEDDING_MODEL_NAME = "openai/clip-vit-base-patch32"
IMAGE_EMBEDDING_DIM = 512

# Vision-модель для чтения дат с афиш (Ollama, нужна отдельная от текстовой Qwen).
VISION_MODEL_NAME = "qwen2.5vl:7b"
IMAGE_DATES_MIN_CONFIDENCE = 0.6

# Модель для LLM-обогащения (извлечение дат, категорий и т.д.)
#LLM_MODEL_NAME = 'deepseek-r1:7b'
LLM_MODEL_NAME = "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"

# Вес дизлайков при построении профиля пользователя
# 0.0 - игнорировать дизлайки
# 1.0 - дизлайки весят столько же, сколько лайки
DISLIKE_WEIGHT = 0.3

# Вес визуального сходства (CLIP) в гибридном профиле; текст — 1 - вес
IMAGE_SIMILARITY_WEIGHT = 0.5

# Веса сигналов профиля similarity в ленте vk_bot (src/ranking/feed.py):
#   profile = 1.0*mean(экспертные like, vk_recs_bot)
#           + 0.5*mean(мои like, vk_bot)
#           - 0.4*mean(мои skip, vk_bot)
#           + 0.25*mean(мои click, vk_bot)
# Экспертные like — ведущий сигнал, личные like разбавляют, skip вычитается
# (и события со skip исключаются из ленты), view в профиль не входит.
EXPERT_LIKE_WEIGHT = 1.0
MY_LIKE_WEIGHT = 0.5
MY_SKIP_WEIGHT = 0.4
MY_CLICK_WEIGHT = 0.25

# Экспертный skip (<EXPERT_VK_ID>, vk_recs_bot) не исключает событие из ленты,
# а мягко понижает его similarity-ранг на эту величину (не жёсткий бан).
# Мой skip по-прежнему исключает событие, rejected исключается отдельно.
EXPERT_SKIP_PENALTY = 0.25

# Вес псевдо-меток LLM при обучении ранкера (warm-start, ниже экспертных;
# события с expert_status используют только экспертную метку).
# v4: вес <= 0.1 и 1:1 сэмплирование LLM-строк к экспертным (Gate 0 G0.18).
LLM_LABEL_WEIGHT = 0.1
LLM_MAX_ROWS_PER_EXPERT = 1.0

# Диапазон user_id искусственных LLM-пользователей (не пересекается с
# реальными VK id) и канал их действий в user_interactions.
SYNTHETIC_USER_ID_MIN = 9_000_000_000
SYNTHETIC_USER_ID_MAX = 9_999_999_999
SYNTHETIC_SOURCE = "synthetic"

# Версионный ранкер (CatBoost). В прод не включается, пока не пройден
# гейт качества на экспертных метках: RANKER_ENABLED=False → baseline.
RANKER_ENABLED = False
# Пусто — брать активную версию из models/registry.json (или baseline,
# если активной/одобренной версии нет). Можно закрепить "ranker_v1".
RANKER_VERSION = ""
RANKER_MODELS_DIR = "models"
# Критерий промоута: CatBoost выше baseline на всех срезах (минимум
# RANKER_MIN_SPLITS срезов) и средний прирост NDCG@10 >= порога.
RANKER_MIN_NDCG_GAIN = 0.02
RANKER_MIN_SPLITS = 3

# Collaborative-кандидаты (ItemKNN/ALS) — только за флагом и только по
# реальным пользователям; синтетика в прод-выдачу не попадает.
COLLAB_ENABLED = False
COLLAB_MIN_REAL_USERS = 3

# Лента vk_bot (src/ranking/feed.py): одна лента по всему актуальному пулу.
# Главный порядок — similarity; skip исключается, like показывается внизу,
# view/click не исключаются (FEED_VIEW_COOLDOWN_DAYS — метка «просмотрено»
# в explain/meta). like не исключается никогда.
FEED_VIEW_COOLDOWN_DAYS = 3

# VK ID владельца и эксперта — только из .env (плейсхолдеры в документации).
OWNER_VK_ID = _env_vk_id("OWNER_VK_ID")
EXPERT_VK_ID = _env_vk_id("EXPERT_VK_ID")

# Пользователи-админы бота выдачи: видят служебную кнопку «?» (объяснение
# показа) в карточке. Текстовая команда /why доступна всем.
ADMIN_USER_IDS = frozenset({OWNER_VK_ID}) if OWNER_VK_ID else frozenset()

# Антиспам VK API для ботов (src/bot/vk_anti_spam.py, vk_bot/vk_recs_bot):
# debounce кнопок, минимальный интервал между сообщениями одному peer'у,
# пауза после VKAPIError[9] Flood control. VKAPIError[14] Captcha — стоп.
VK_BUTTON_DEBOUNCE = 1.5
VK_MIN_MESSAGE_INTERVAL = 1.5
VK_FLOOD_PAUSE_SECONDS = 30.0


