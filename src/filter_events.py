import argparse
import re
from collections import Counter

from sqlalchemy import text
from src.database.db import engine


def _norm(value) -> str:
    return " ".join(str(value or "").lower().replace("ё", "е").split())


OPEN_CALL_STRONG_RE = re.compile(
    r"open[\s_-]?call|"
    r"(?:объявля\w*|открыва\w*|открыт\w*|запуска\w*|стартова\w*|ид[её]т|"
    r"при[её]м|принима\w*|набор|подач\w*)\s+[^.\n]{0,50}"
    r"(?:опен[\s-]?колл|опенколл)|"
    r"(?:опен[\s-]?колл|опенколл)[^.\n]{0,50}"
    r"(?:при[её]м|заявк|набор|открыт)"
)
OPEN_CALL_STRONG_RE2 = re.compile(
    r"при[её]м\s+заявок|подач[аи]\s+заявок|принимаем\s+заявки|"
    r"заявк[аи]\s+на\s+участие|"
    r"набор\s+(?:участников|художников|авторов|учеников|детей)|"
    r"(?:открываем|продолжаем|объявляем|ид[её]т|открыт)\s+набор\b|"
    r"набор\s+(?:на|в)\s+(?:программ|курс|обучени|лаборатор|студи|групп)|"
    r"конкурсн\w*\s+отбор|отбор\w*\s+на\s+грант|"
    r"грант\w*\s+на\s+(?:обучение|участие|проект)|"
    r"объявля\w*\s+(?:открытый\s+)?конкурс|открытый\s+конкурс"
)
OPEN_CALL_HEAD_RE = re.compile(
    r"конкурс\w*\s+талантов[^.\n]{0,140}"
    r"(?:открывает|приглаша|набор|участник|заявк)"
)

SERVICE_TITLE_RE = re.compile(
    r"режим\s+работы|график\s+работы|уважаемые\s+посетители|"
    r"праздничн\w*\s+дни|"
    r"закрыт\w*\s+(?:для\s+посетителей|на\s+праздник|на\s+каникул)|"
    r"техническ\w*\s+причин|санитарн\w*\s+день|"
    r"замыкани\w*|закрыти\w*\s+галереи"
)
SERVICE_RAW_RE = re.compile(
    r"режим\s+работы|график\s+работы|уважаемые\s+посетители|"
    r"техническ\w*\s+причин|санитарн\w*\s+день|"
    r"планируйте\s+визит|работаем\s+в\s+прежнем\s+графике|"
    r"закроем\s+двери|закрыт\w*\s+(?:для\s+посетителей|на\s+праздник|на\s+каникул)|"
    r"будет\s+закрыт|будут\s+закрыты|"
    r"уходит\s+на\s+зимние\s+каникулы|"
    r"приносим\s+извинения"
)
OTHER_TITLE_RE = re.compile(
    r"^привет\b|^с\s+дн[её]м\b|^день\s+(?:волонтер|открытых|рождени)\w*|"
    r"^поздравля\w*"
)
GREETING_STRONG_TITLE_RE = re.compile(
    r"^с\s+новым\s+годом\b|^с\s+наступающим\b"
)
GREETING_OPENING_TITLE_RE = re.compile(r"^(?:дорогие\s+)?друзья[!,.\s]*$")
GREETING_WEAK_TITLE_RE = re.compile(
    r"поздрав\w*[^.\n]{0,60}с\s+(?:наступающим\s+)?новым\s+годом|"
    r"с\s+наступающим\s+(?:вас\s+)?новым\s+годом"
)
GREETING_RAW_START_RE = re.compile(
    r"^(?:дорогие\s+друзья|друзья)[!,.\s]+"
    r"(?:пусть\b|с\s+новым\s+годом\b|с\s+наступающим\b|"
    r"поздрав\w*\b|счастливого\s+нового\s+года\b|"
    r"вот\s+и\s+подходит\s+к\s+концу\s+год)"
)
GALLERY_AD_RAW_RE = re.compile(
    r"варианты\s+сотрудничества|экспозици\w*\s*[-–]\s*продаж|"
    r"выставляем\s+ваши\s+работы|по\s+вопросам\s+экспозиции"
)
SERIES_RECOMMEND_RE = re.compile(
    r"^рекомендуем\b[^.]{0,120}(?:кино|сериал|фильм)"
)

DIGEST_TITLE_RE = re.compile(
    r"дайджест|#?ang_digest|\bdigest\b|"
    r"подборк\w*\s+(?:проектов|событий|выставок|мероприят|новост|интересн|мест|идей)|"
    r"новостн\w*\s+подборк|"
    r"что\s+посмотреть|куда\s+сходить|"
    r"что\s+будет.{0,60}(?:недел|выходн)|"
    r"планы\s+на\s+выходные|"
    r"афиша\s+(?:на\s+)?(?:недел|выходн)|"
    r"расписание\s+на\s+(?:ближайш|недел)|"
    r"^неделя\s+в\s+музее|главное\s+за\s+неделю|"
    r"^культурные\s+выходные\b|"
    r"^мастер-классы\b|^экскурсии\b|^лекции\b|"
    r"^мероприятия\s+в\s+|"
    r"^события\s+в\s+.+\s+на\s+этой\s+неделе|"
    r"^выставки\s+в\s+(?:москве|санкт-петербурге|петербурге|регионах)\b|"
    r"^выставки\s+современного\s+искусства\s+в\s+регионах\b|"
    r"^выставочные\s+проекты\s+в\s+|^ярмарки\s+искусства\b|"
    r"вспоминаем\s+выставочн"
)
DIGEST_RAW_RE = re.compile(
    r"дайджест|#?ang_digest|\bdigest\b|"
    r"планы\s+на\s+выходные|"
    r"что\s+посмотреть|куда\s+сходить|"
    r"что\s+будет.{0,60}(?:недел|выходн)|"
    r"афиша\s+(?:на\s+)?(?:недел|выходн)|"
    r"расписание\s+на\s+(?:ближайш|недел)|"
    r"события\s+в\s+.+\s+на\s+этой\s+неделе|"
    r"главное\s+за\s+неделю|"
    r"неделя\s+в\s+музее|"
    r"в\s+подборке\s+1703|подборк\w*\s+1703|"
    r"новостн\w*\s+подборк|подборк\w*\s+новост|"
    r"еженедельн\w*\s+подборк|"
    r"большой\s+выставочный\s+дайджест|"
    r"самые\s+яркие\s+новости|"
    r"сохраняйте\s+подборк|"
    r"планы\s+на\s+каникулы|"
    r"собрали\s+подборку|"
    r"подборк\w*\s+[^.\n]{0,40}новост|"
    r"подборк\w*\s+[^.\n]{0,25}1703|"
    r"новостями[^.\n]{0,40}за\s+неделю|"
    r"главными\s+[^.\n]{0,30}новостями\s+в\s+мире\s+искусства|"
    r"в\s+карточках\s+новой\s+подборк|"
    r"подводим\s+итоги\s+ноября|"
    r"вспоминаем\s+выставочн"
)

PROMO_TITLE_RE = re.compile(
    r"пушкинск\w*\s+карт|молод[её]жн\w*\s+билет|карт[аы]\s*[«\"']?гост|"
    r"\bподписк|"
    r"\bрозыгрыш|\bразыгр\w*|промокод|\bкупон|"
    r"\bскидк|\bакци[яию]\b|"
    r"специальное\s+предложение|спецпредложен|"
    r"подарочн\w*\s+(?:билет|сертификат)|"
    r"\bдарим\b|"
    r"специальн\w*\s+акци|"
    r"\bлотере[яи]|"
    r"выгодн\w*\s+(?:предложен|цена|билет)|"
    r"ограниченное\s+предложение"
)
PROMO_RAW_RE = re.compile(
    r"\bразыгр\w*|\bрозыгрыш|промокод|\bкупон\b|"
    r"пушкинск\w*\s+карт|молод[её]жн\w*\s+билет|карт[аы]\s*[«\"']?гост|"
    r"\bподписк|"
    r"действует\s+специальн|специальн\w*\s+цена|"
    r"к\s+приобретению|штучный\s+подарок|"
    r"ограниченное\s+предложение|предложение\s+ограничено|"
    r"приглашаем\s+всех\s+за\s+приобретением|"
    r"подарочн\w*\s+(?:билет|сертификат)|"
    r"подар\w*\s+[^.]{0,60}билет"
)

MERCH_TITLE_RE = re.compile(
    r"\bмерч\b|сувенир|подарочн\w*\s+(?:набор|билет|сертификат|карт)|"
    r"фирменн\w*\s+магазин|книжный\s+магазин|"
    r"\bсвеч[аи]\b|\bброш[ьи]\b|\bплатк|\bблокнот|\bпазл|"
    r"стикер\w*\s+с\s+работами|открытк\w*\s+и\s+стикер|"
    r"магазин\s+дома\s+культуры|"
    r"коллекци\w*\s+(?:мерча|сувенир)|"
    r"новые\s+работы.*каталог"
)
MERCH_RAW_RE = re.compile(
    r"коллекци\w*\s+мерча|\bколлекцию\s+мерча|"
    r"\bмерч\b|"
    r"в\s+сувенирном\s+магазине\s+можно\s+найти|"
    r"магазин\s+дома\s+культуры|"
    r"коллекци\w*\s+сувениров|"
    r"набор\w*\s+можно\s+приобрести|"
    r"в\s+книжном\s+магазине\b|"
    r"по\s+вопросам\s+наличия\s+и\s+стоимости"
)

NEWS_TITLE_RE = re.compile(
    r"подведени\w*\s+итог|подводим\s+итоги|"
    r"\bитоги\b|"
    r"фотоотч[её]т|"
    r"так\s+прошл|"
    r"состоял(?:ось|ся|ась)|\bсостоял(?:ись|ась)?\b|"
    r"\bотметил(?:и|а)?\b|отпраздновал|\bотпраздновал\w*|"
    r"\bпрошл(?:о|а|и)\b|\bпрошл[аио]\b|\bпрошел\b|"
    r"\bновост|"
    r"^рассказываем\s+о\s+(?:наших\s+)?планах|планы\s+на\s+год|"
    r"^год\s+в\s+[а-яa-z]|"
    r"^20\d{2}(?:-?й)?\s+(?:год\s+)?стал\b|"
    r"^проверяем\s+готовность\s+к\s+новому\s+году|"
    r"^вспоминаем,?\s+что\s+(?:успело|произошло|удалось)"
)
NEWS_RAW_RE = re.compile(
    r"\bновост|\bитоги\b|подведени\w*\s+итог|подводим\s+итоги|"
    r"^(?:1703:\s*)?мир\s+искусства\b|"
    r"\bсостоял(?:ось|ся|ась)?\b|\bпрошл[аио]\b|\bпрошли\b|\bпрошел\b|"
    r"\bотметил(?:и|а)?\b|отпраздновал|\bпраздновал\w*|"
    r"фотоотч[её]т|репортаж|"
    r"объявил|назначен|сообщает|стало\s+известно|"
    r"пресс-релиз|завершил\w*|получил\w*\s+(?:премию|награду)|"
    r"вышел\s+обзор"
)

EVENT_TITLE_RE = re.compile(
    r"выставк|экспозиц|вернисаж|выставочн|"
    r"\bлекци|лектор|концерт|перформанс|спектакл|мастер[\s-]?класс|"
    r"фестивал|экскурси|показ|"
    r"презентаци\w*\s+(?:альбома|книги|проекта|каталога)|"
    r"\bпроект(?:[аеуы]|ов|ам|ами|ах|ом|н\w*)?\b|"
    r"биеннале|триеннале|"
    r"ярмарк|кинопоказ|премьер|мероприят|событи|маршрут|квест|"
    r"игра-выставк|выставка-игра|арт-стен|арт-объект|инсталляц|мурал"
)
EVENT_RAW_STRONG_RE = re.compile(
    r"выстав(?:к|ок|очн)|экспозиц|вернисаж|экспонир|"
    r"\bперформанс|\bлекци|лектор|\bконцерт|мастер[\s-]?класс|"
    r"\bфестивал|\bспектакл|\bэкскурси|"
    r"презентаци\w*\s+(?:альбома|книги|проекта|каталога)|"
    r"биеннале|триеннале|кинопоказ|арт-стен|арт-объект|"
    r"инсталляц|мурал"
)
EVENT_RAW_WEAK_RE = re.compile(
    r"\bоткрыти|\bпоказ(?:ы|ов|а|ам|ах|ом)?\b|"
    r"\bпроект(?:[аеуы]|ов|ам|ами|ах|ом|н\w*)?\b|"
    r"\bярмарк|\bвстреч|\bтурнир|\bчтени|\bпремьер|\bмероприят|"
    r"\bсобыти|\bпутешестви|\bмаршрут|\bквест"
)
ACTIVE_EVENT_SIGNAL_RE = re.compile(
    r"откроется|открылась|открылись|открыта|открыт\b|"
    r"можно\s+увидеть|увидеть\s+выставку|работает\s+до|продолжает\s+работу|"
    r"приглашаем|ждем\s+в|ждем\s+вас|успейте|вход\s+свободн|"
    r"приходите|присоединяйтесь|"
    r"пройдет|состоится|будет\s+проходить|регистрац|"
    r"до\s+\d{1,2}\s+"
    r"(?:январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|"
    r"октябр|ноябр|декабр)"
)
HEAD_EVENT_FORMAT_RE = re.compile(
    r"выставк[аиуео]|выставка-игра|выставки\s+[«\"]|"
    r"экспозиц|вернисаж|спектакл|мастер[\s-]?класс|"
    r"фестивал|экскурси|\bлекци|\bпоказ(?:ы|ов|а|ам|ах|ом)?\b|"
    r"биеннале|триеннале|программ\w*\s+вечера"
)


def classify_content_rules(
    title, raw_text, venue=None, dates=None
) -> tuple[str, bool]:
    """Правила content_type/is_single_event по title + raw_text.

    Консервативно: реальные выставки/события не отсекаются из-за
    упоминаний акций/новостей/мерча в тексте. ``venue`` и ``dates``
    оставлены в сигнатуре для контекста/расширений.
    """
    _ = venue, dates
    t = _norm(title)
    r = _norm(raw_text)
    head = r[:300]
    head500 = r[:500]
    head600 = r[:600]
    title_has_event = bool(EVENT_TITLE_RE.search(t))

    if (
        OPEN_CALL_STRONG_RE.search(t)
        or OPEN_CALL_STRONG_RE.search(head600)
        or OPEN_CALL_STRONG_RE2.search(t)
        or OPEN_CALL_STRONG_RE2.search(head600)
        or OPEN_CALL_HEAD_RE.search(t)
        or OPEN_CALL_HEAD_RE.search(head)
    ):
        return "open_call", False
    holiday_service = bool(re.search(r"праздничн\w*\s+дни", t))
    holiday_event = holiday_service and bool(
        re.search(
            r"выставк\w*[^.\n]{0,80}"
            r"(?:можно\s+(?:будет\s+)?посетить|приглашаем|"
            r"работает|открыта|жд[её]т|жд[её]м)",
            r,
        )
    )
    if (
        SERVICE_TITLE_RE.search(t) and not holiday_event
    ) or (
        SERVICE_RAW_RE.search(head) and not title_has_event
    ):
        return "other", False
    if GALLERY_AD_RAW_RE.search(head600):
        return "other", False
    if SERIES_RECOMMEND_RE.search(head) and not title_has_event:
        return "other", False
    if OTHER_TITLE_RE.search(t):
        return "other", False
    greeting_invitation = bool(
        re.search(r"(?:жд[её]м|приглашаем)\s+(?:вас\s+)?(?:на|в)\b", r)
        and (EVENT_RAW_STRONG_RE.search(r) or EVENT_RAW_WEAK_RE.search(r))
    )
    if not greeting_invitation and (
        GREETING_STRONG_TITLE_RE.search(t)
        or (GREETING_WEAK_TITLE_RE.search(t) and not title_has_event)
        or (
            GREETING_OPENING_TITLE_RE.search(t)
            and not title_has_event
            and GREETING_RAW_START_RE.search(r)
        )
    ):
        return "other", False
    if DIGEST_TITLE_RE.search(t) or DIGEST_RAW_RE.search(r):
        return "digest", False
    if PROMO_TITLE_RE.search(t):
        return "promo", False
    if MERCH_TITLE_RE.search(t):
        return "merch", False
    if not title_has_event:
        if PROMO_RAW_RE.search(head500) and not HEAD_EVENT_FORMAT_RE.search(
            head500
        ):
            return "promo", False
        if MERCH_RAW_RE.search(r):
            return "merch", False

    active_signal = bool(ACTIVE_EVENT_SIGNAL_RE.search(r))
    future_event = bool(
        re.search(r"пройдет|состоится|будет\s+проходить", r)
        and EVENT_RAW_STRONG_RE.search(r)
    )
    if (
        NEWS_TITLE_RE.search(t)
        and not (title_has_event and active_signal)
        and not (
            future_event
            and re.search(r"подведени\w*\s+итог", t)
        )
    ):
        return "news", False
    if NEWS_RAW_RE.search(head) and not title_has_event and not active_signal:
        return "news", False
    if EVENT_TITLE_RE.search(t) or EVENT_RAW_STRONG_RE.search(r):
        return "event", True
    if active_signal and EVENT_RAW_WEAK_RE.search(r):
        return "event", True
    return "other", False


def classify_events(dry_run: bool = False):
    """Безопасно заполняет content_type/is_single_event для NULL-строк.

    Уже заполненные значения не перезаписываются.
    """
    with engine.begin() as conn:
        rows = (
            conn.execute(
                text(
                    """
                    SELECT id, title, raw_text, address, start_date, end_date
                    FROM events
                    WHERE content_type IS NULL OR is_single_event IS NULL
                    """
                )
            )
            .mappings()
            .all()
        )
        updates = []
        counts = Counter()
        for row in rows:
            content_type, is_single_event = classify_content_rules(
                row["title"],
                row["raw_text"],
                row["address"],
                (row["start_date"], row["end_date"]),
            )
            updates.append(
                {
                    "id": row["id"],
                    "content_type": content_type,
                    "is_single_event": is_single_event,
                }
            )
            counts[content_type] += 1

        if dry_run:
            summary = ", ".join(
                f"{label}={count}" for label, count in sorted(counts.items())
            )
            print(
                f"[dry-run] Будет классифицировано {len(updates)} записей"
                f"{': ' + summary if summary else ''}"
            )
            return counts

        if updates:
            conn.execute(
                text(
                    """
                    UPDATE events
                    SET content_type = COALESCE(content_type, :content_type),
                        is_single_event = COALESCE(
                            is_single_event, :is_single_event
                        )
                    WHERE id = :id
                    """
                ),
                updates,
            )
        summary = ", ".join(
            f"{label}={count}" for label, count in sorted(counts.items())
        )
        print(
            f"Классифицировано {len(updates)} записей"
            f"{': ' + summary if summary else ''}"
        )
        return counts


def filter_events(dry_run: bool = False, classify_only: bool = False):
    if not classify_only:
        with engine.begin() as conn:
            # 1. Маркеры навигации (мусорные слова)
            junk_keywords = [
                "купить билет", "аудиогид", "смотреть все", "циклы выставок",
                "персональные выставки", "партнерские проекты",
                "зарегистрироваться", "правила посещения", "контакты",
                "о нас", "политика"
            ]

            # 2. Маркеры, указывающие на то, что это событие
            event_markers = [
                "выставк", "экспозиц", "вернисаж", "открытие",
                "перформанс", "лекци", "проект"
            ]

            for keyword in junk_keywords:
                # Удаляем только если есть мусорное слово и НЕТ маркера события
                event_conditions = " AND ".join(
                    [f"raw_text NOT ILIKE '%{em}%'" for em in event_markers]
                )
                where_clause = (
                    f"(title ILIKE :kw OR raw_text ILIKE :kw) "
                    f"AND ({event_conditions})"
                )
                params = {"kw": f"%{keyword}%"}

                # Сначала считаем и логируем, сколько строк будет затронуто
                count_query = text(f"SELECT COUNT(*) FROM events WHERE {where_clause}")
                to_delete = conn.execute(count_query, params).scalar() or 0
                if to_delete == 0:
                    continue

                if dry_run:
                    print(
                        f"[dry-run] Будет удалено {to_delete} записей "
                        f"по ключу '{keyword}'"
                    )
                    continue

                print(f"К удалению {to_delete} записей по ключу '{keyword}'")
                delete_query = text(f"DELETE FROM events WHERE {where_clause}")
                result = conn.execute(delete_query, params).rowcount

                if result > 0:
                    print(f"Удалено {result} записей по ключу '{keyword}'")

            # 3. Удаляем записи, где нет маркеров событий вообще
            event_conditions_all = " AND ".join(
                [f"raw_text NOT ILIKE '%{em}%'" for em in event_markers]
            )
            where_all = f"raw_text IS NOT NULL AND {event_conditions_all}"

            count_all = conn.execute(
                text(f"SELECT COUNT(*) FROM events WHERE {where_all}")
            ).scalar() or 0
            if dry_run:
                print(
                    f"[dry-run] Будет удалено {count_all} записей "
                    "без маркеров событий."
                )
            else:
                print(f"К удалению {count_all} записей без маркеров событий.")
                delete_query = text(f"DELETE FROM events WHERE {where_all}")
                result = conn.execute(delete_query).rowcount
                print(f"🗑Удалено {result} записей без маркеров событий.")
    else:
        print("Только классификация content_type/is_single_event (без удаления).")

    classify_events(dry_run=dry_run)

    # 4. Проверяем, сколько осталось
    with engine.begin() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM events")).scalar()
        if dry_run:
            print(
                f"[dry-run] Изменения не применялись. Сейчас в БД {total} записей."
            )
        else:
            print(f"Осталось {total} записей для LLM-обработки.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Фильтрация мусорных событий")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="только показать, сколько строк было бы удалено/классифицировано, "
             "ничего не меняя",
    )
    parser.add_argument(
        "--classify-only",
        action="store_true",
        help="не удалять строки, только заполнить content_type/is_single_event "
             "для NULL-записей",
    )
    args = parser.parse_args()
    filter_events(dry_run=args.dry_run, classify_only=args.classify_only)
