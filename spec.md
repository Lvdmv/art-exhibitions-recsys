# SPEC: Взвешенный профиль similarity (экспертная метрика ведущая; холодный старт — экспертные)

## Цель
Профиль similarity для любого пользователя: экспертные like (ведущая, 1.0) + личные like/skip/click (разбавляют); холодный старт (нет истории) → только экспертные like (не пустой профиль); по мере обратной связи → правило.

## Не-цели
- НЕ менять `RANKER_ENABLED` (False), `COLLAB_ENABLED` (False).
- НЕ трогать `favorites`, `user_tags`, `llm_genre`, `model_version`, `meta`.
- НЕ менять сортировку ленты (similarity главная, like внизу, skip исключается).
- НЕ делать UI-фильтры/новые ленты.

## Функциональные требования
1. **Профиль similarity** — для любого `user_id`:
   - **Экспертные `like`** (313006830, `vk_recs_bot`) — вес **1.0** (ведущий) — всегда (в т.ч. холодный старт);
   - **Личные `like`** (`user_id`, `vk_bot`) — **0.5** — если есть;
   - **Личные `skip`** — **−0.4** — если есть (исключаются из ленты);
   - **Личные meaningful click** — **0.25** — если есть;
   - `view` — не в профиль; `rejected` — исключается.
2. **Холодный старт** (нет `user_interactions`): профиль = только экспертные like (1.0) — не пустой (**expert_like=191** <!-- ОБНОВЛЕНО: было 172 -->); рекомендации — по экспертному вкусу.
3. **Есть обратная связь**: правило (эксперт 1.0 + личные like 0.5 − skip 0.4 + click 0.25).
4. **Нет экспертных like** (крайний случай): только личные like/skip/click (fallback).
5. **`profile_counts`** — для всех (в `explain`/`meta`): `expert_like`, `my_like`, `my_skip`, `my_click` — фактические (у нового — `my_*=0`, `expert_like=191`; у 1602713 — **191/58/63/114** <!-- ОБНОВЛЕНО: было 172/50/55/107 -->).
6. **`explain`/«Почему?»** — `profile_weights` (expert 1.0, my_like 0.5, my_skip −0.4, my_click 0.25), `profile_counts` (expert_like/my_like/my_skip/my_click), `expert_skip_penalty` (0.25) — для всех.

## Критерии приёмки
- [ ] **Холодный старт** (новый `user_id` без `user_interactions`): `get_feed` — по экспертным like (**191**); `profile_counts` — `expert_like=191`, `my_*=0`; top-10 — не пустой (экспертный вкус).
- [ ] **1602713**: `profile_counts` — **191/58/63/114**; top-10 — **[78022, 79571, 75245, 74901, 80191, 80161, 79853, 80078, 80097, 74914]** <!-- ОБНОВЛЕНО: было [78022, 79571, 80051, 75245, 74901, 80191, 80161, 79853, 80078, 80097] -->
- [ ] **С обратной связью** (тестовый user): `profile_counts` — expert 191 + my_like/my_skip/my_click (1/1/1); профиль — по правилу.
- [ ] `explain(1602713, top_id)` — `profile_weights`/`profile_counts`/`expert_skip_penalty`.
- [ ] `RANKER_ENABLED=False`, `COLLAB_ENABLED=False`.
- [ ] `favorites`/`user_tags`/`llm_genre`/`model_version`/`meta` — не сломаны.
- [ ] `compileall` — OK.

## Граничные случаи
- Новый пользователь (нет истории) → экспертные like (1.0), `my_*=0`; профиль — не пустой.
- Есть личные like/skip → правило (эксперт 1.0 + личные 0.5/−0.4/0.25).
- Нет экспертных like → только личные (fallback).
- Личный skip — исключается из ленты; экспертный skip — штраф 0.25 (не исключается).
- Личный like + экспертный skip — личный like перекрывает штраф (может быть в топе).

## Конституция (обязательные правила)
- Не коммить `.env`.
- Не `git push --force`.
- Не трогать `RANKER_ENABLED`/`COLLAB_ENABLED` без разрешения.
- README — точечные правки (не раздувать).
- Не ломать `favorites`/`user_tags`/`llm_genre`/`model_version`/`meta`.
- **`spec.md` — только пользователь.** Агент **не редактирует** `spec.md`. Агент **может предложить** правку (в ответе: «в spec не хватает X — добавить?»), но **не вносит** её сам. Утверждает/правит — **только пользователь** (или явное разрешение пользователя). `plan.md`/`tasks.md`/код — по **утверждённому** `spec.md`.
- **Агент НЕ делает `git push` и НЕ деплоит на VPS** (не `git pull`/`docker compose up --build`/перезапуск) **без явного разрешения пользователя**. Коммит — локально (если нужно); push/деплой — **только** по явному разрешению („разрешаю/отправляю/деплой“).

## Конфигурация VPS <!-- ОБНОВЛЕНО: добавлено -->
- **2 vCPU, 4 GB RAM, 39 GB диск** (Yandex Cloud, Ubuntu 24.04).
- `ENABLE_LLM=false` (LLM/vision на VPS не запускаются; `image_dates`/`llm_enricher` — локально на ПК или API).
- `RANKER_ENABLED=False`, `COLLAB_ENABLED=False`.
- **`LLM_LABEL_WEIGHT=0.1`** (локально и на VPS — синхронизировать; ранее на VPS было 0.25 <!-- ОБНОВЛЕНО -->), `LLM_MAX_ROWS_PER_EXPERT=1.0` (1:1), `uncertain` исключён, `llm_cap_ratio=1.0`.

## Gate 0 — Training Preconditions (Data Quality Gate)
Обучение ранкера **НЕ запускается**, если любой пункт **FAIL**. Агент обязан прогнать Gate 0 и показать отчёт (PASS/FAIL/WARN + числа) **ДО обучения**. Блокирующий FAIL → стоп; WARNING → можно обучать, но отметить в отчёте.

### A. Целостность данных
- **G0.1** Дубликаты `event_id` в датасете = 0.
- **G0.2** `expert_status ∈ {liked, skipped, rejected}`; `labeled_at IS NULL = 0`. Проверка только для строк, попадающих в датасет (`liked`, `skipped`), `rejected` вне области.
- **G0.3** Доля пропусков по ключевым фичам **`similarity`, `is_active_at_cutoff`** ≤ 20% в train и test. <!-- ОБНОВЛЕНО: `days_to_start_at_cutoff` убран из FEATURES v4 (вариант b); про нераспарсенные даты — см. «Правило про нераспарсенные даты» ниже -->
- **G0.3a (правило про нераспарсенные даты)** <!-- ОБНОВЛЕНО: добавлено -->: если `days_to_start_at_cutoff`/`days_to_end_at_cutoff` возвращаются в FEATURES — **только** после Gate 0 v5 (NaN <20%, PSI <1.0); нераспарсенные даты (`start_date IS NULL`) — **не** заполнять фикцией (`date_missing_flag` — **не** в FEATURES, т.к. был константой на test); **исключать** из обучения/признаков **только** по правилу (не «молча»).

### B. Разбивка train/test
- **G0.4** `train_test_id_overlap = 0`.
- **G0.5** `max(labeled_at_train) < min(labeled_at_test)`.
- **G0.6** `test_label_sources == ['expert']`; sampled/LLM в test = 0.
- **G0.7** `n_test ≥ 60` и `n_pos_test ≥ 10` на каждый срез (60/40, 70/30, 80/20, before/after). <!-- ОБНОВЛЕНО: добавить (опционально) порог n_train/n_pos_train: n_train ≥ 50, n_pos_train ≥ 20 (FAIL, если меньше) -->

### C. Дисбаланс и class shift
- **G0.8** `positive_rate = доля expert_status == 'liked'`. `|positive_rate_train − positive_rate_test| ≤ 0.10` → PASS; `> 0.10` → FAIL.
- **G0.9** `positive_rate < 0.05` или `> 0.95` → WARNING (не блок).
- **G0.10** `skipped_test > 0` → PASS; `== 0` → FAIL.

### D. Feature distribution shift (PSI)
- **G0.11** PSI по каждой фиче из FEATURES (train vs test): `< 1.0` PASS; `1.0–2.0` WARNING; `> 2.0` FAIL. Список признаков = текущий FEATURES (автоматически, не фиксированный).
- **G0.12** Test-константные признаки: `std(test) == 0` и `std(train) > 0` → FAIL (список).
- **G0.13** `|missing_rate_train − missing_rate_test|` по ключевым фичам ≤ 0.15 → PASS; `> 0.15` → FAIL.

### E. Утечки
- **G0.14** `similarity` строго по train-профилю (`max_err == 0`).
- **G0.15** `expert_likes` в test = 0; `test_expert_skip_penalty_nonzero = 0`.
- **G0.16** sampled/LLM `created_at < cutoff` (`created_ge_cutoff = 0`).
- **G0.17** Нет фич, вычисленных из `labeled_at` test.
- **G0.18** LLM-строки в train: `uncertain` исключены; вес ≤ 0.1 (или сэмплирование 1:1). **`LLM_LABEL_WEIGHT=0.1`** (синхронизировать с VPS <!-- ОБНОВЛЕНО -->).

### F. Отчёт
Агент показывает таблицу по каждому срезу: пункт | значение (train/test) | PASS/FAIL/WARN. Итог: Gate 0 PASS → можно обучать; FAIL → список что чинить, обучение не запускать.

## Примечания <!-- ОБНОВЛЕНО: добавлено -->
- **`expert_skip_penalty`** — **не** в FEATURES (удалён, вариант b), но остаётся в `feed.py` как **пост-ранговый штраф 0.25** (`_annotate_expert_skip_penalty` + `_feed_sort_key`) — **не** признак ранкера.
- **`days_to_start_at_cutoff`** — **не** в FEATURES v4 (удалён, вариант b); возврат — **только** после Gate 0 v5 (NaN <20%, PSI <1.0).
- **`is_active_at_cutoff`** — в FEATURES v4; в `ranker_v4` — **41.67% importance** (выше `similarity` 28.31%) — **проверить** на признаковое смещение/утечку **до** фичеинжиниринга.
- **Vision-даты** (38 train без `start_date`): 27/38 с датой, `high=22`/`low=5`, `year_mismatch=5` (166,167,173,177,184), `training_eligible=17`; `id=26` — FAIL/low; **в `events` не записано** — ждёт ручной сверки 10 и решения.
- **Фичеинжиниринг** — **после** дат/Gate 0 v5; **A** производные эмбеддингов, **B** лаги/агрегаты (train-only до cutoff), **C** качество карточки; **Gate 0** для каждого; **не** — константы test, **не** — агрегаты по всему датасету, **не** — сырые 384d, **не** — лаги пользователя в общий ранкер.
