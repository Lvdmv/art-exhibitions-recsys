import os
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv()

ENABLE_LLM = os.getenv("ENABLE_LLM", "true").strip().lower() not in ("0", "false", "no", "off")


def run_step(script_name, description, extra_args=None):
    print(f"\n{'=' * 50}")
    print(f"Запуск: {description}")
    print(f"{'=' * 50}")

    cmd = [sys.executable, "-m", script_name]
    if extra_args:
        cmd.extend(extra_args)

    try:
        result = subprocess.run(cmd, check=True, text=True)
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

    if ENABLE_LLM:
        # 3. Даты и метаданные с афиш через vision-модель (только VK, актуальный пул)
        run_step(
            "src.image_dates",
            "Извлечение названия, автора и дат с афиш",
            extra_args=["--pool-only"],
        )

        # 4. LLM-обогащение (Qwen получает проверенные данные с афиши как подсказку)
        run_step(
            "src.llm_enricher",
            "LLM-обогащение (Qwen 2.5)",
            extra_args=["modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"]
        )
    else:
        print("\nENABLE_LLM=false: шаги image_dates и llm_enricher пропущены")

    # 5. Генерация эмбеддингов
    run_step("src.generate_embeddings", "Генерация эмбеддингов")

    # 6. CLIP-эмбеддинги афиш
    run_step(
        "src.generate_image_embeddings",
        "Генерация CLIP-эмбеддингов афиш",
    )

    print("\nПАЙПЛАЙН ЗАВЕРШЕН УСПЕШНО!")
