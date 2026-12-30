# Задачи

Документ хранится в git; реальные источники/галереи и секреты сюда не попадают.

- [x] Взвешенный профиль similarity: экспертные like `1.0`, личные like `0.5`, skip `-0.4`, click `0.25`.
- [x] `profile_counts`/`profile_weights`/`expert_skip_penalty` в `explain`/`meta` для всех пользователей.
- [x] Fallback при отсутствии экспертных like: профиль по личным действиям; при отсутствии и их — `cold_start`.
- [x] Anti-spam обоих ботов (`src/bot/vk_anti_spam.py`).
- [x] `galleries_config.py` удалён из git и истории; добавлен `galleries_config.example.py`.
- [x] `spec.md`, `plan.md`, `tasks.md` в git; `.env`, `galleries_config.py`, `logs/`, `models/`, `*.pkl` в `.gitignore`.
