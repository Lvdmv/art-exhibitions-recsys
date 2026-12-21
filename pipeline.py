import subprocess
import sys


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

    # 3. LLM-обогащение (сначала быстрая модель, потом умная)
    run_step(
        "src.llm_enricher",
        "LLM-обогащение (Qwen 2.5)",
        extra_args=["modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"]
    )
    run_step(
        "src.llm_enricher",
        "LLM-обогащение (DeepSeek для сложных случаев)",
        extra_args=["deepseek-r1:7b"]
    )

    # 3.5. Очистка записей, которые не смогли обработать LLM
    run_step("src.cleanup_nulls", "Очистка записей без данных от LLM")

    # 4. Генерация эмбеддингов
    run_step("src.generate_embeddings", "Генерация эмбеддингов")

    # 5. CLIP-эмбеддинги афиш
    run_step(
        "src.generate_image_embeddings",
        "Генерация CLIP-эмбеддингов афиш",
    )

    # 6. Даты с афиш через vision-модель (только актуальный пул)
    run_step(
        "src.image_dates",
        "Извлечение дат с афиш",
        extra_args=["--pool-only"],
    )

    print("\nПАЙПЛАЙН ЗАВЕРШЕН УСПЕШНО!")