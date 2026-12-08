import subprocess
import sys


def run_step(script_name, description):
    print(f"\n{'=' * 50}")
    print(f"Запуск: {description}")
    print(f"{'=' * 50}")

    try:
        # Запускаем скрипт как отдельный процесс
        result = subprocess.run(
            [sys.executable, "-m", script_name],
            check=True,
            text=True
        )
        print(f"Успешно завершено: {description}")
    except subprocess.CalledProcessError as e:
        print(f"Ошибка в шаге '{description}': {e}")
        sys.exit(1)


if __name__ == "__main__":
    print("ЗАПУСК ПОЛНОГО ПАЙПЛАЙНА ОБРАБОТКИ ДАННЫХ")

    # 1. Парсинг (выберите нужные)
    run_step("src.parsers.universal_gallery_parser", "Парсинг галерей")
    run_step("src.parsers.vk", "Парсинг ВКонтакте")

    # 2. Фильтрация мусора
    run_step("src.filter_events", "Фильтрация мусора (навигация, аудиогиды)")

    # 3. LLM-обогащение
    run_step("src.llm_enricher", "LLM-обогащение (даты, категории, summary)")

    # 4. Генерация эмбеддингов
    run_step("src.generate_embeddings", "Генерация эмбеддингов")

    print("\nПАЙПЛАЙН ЗАВЕРШЕН УСПЕШНО!")