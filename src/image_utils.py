"""Скачивание и подготовка картинок для пайплайна (CLIP и vision-модель)."""

import io
import re
from urllib.parse import urlparse

import requests
from PIL import Image

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
CS_RE = re.compile(r"([?&])cs=\d+x\d+")


def prepare_image_url(url: str, max_side: int | None = None) -> str:
    """Для CDN ВКонтакте просит уменьшенную копию через параметр cs=."""
    if not max_side:
        return url
    host = (urlparse(url).hostname or "").lower()
    if not host.endswith("userapi.com") or "cs=" not in url:
        return url
    return CS_RE.sub(rf"\g<1>cs={int(max_side)}x0", url)


def download_image(url: str, timeout: int = 60, attempts: int = 3) -> bytes:
    """Скачивает картинку по URL. Бросает исключение при ошибке/не картинке."""
    import time

    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            # VK CDN иногда отвечает 499/5xx — пробуем ещё раз.
            if response.status_code in (429, 499) or response.status_code >= 500:
                raise requests.HTTPError(
                    f"HTTP {response.status_code} для {url}", response=response
                )
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if content_type and not content_type.lower().startswith("image/"):
                raise ValueError(f"не картинка: Content-Type={content_type!r}")
            if not response.content:
                raise ValueError("пустой ответ")
            return response.content
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(attempt)
    raise last_error


def prepare_image(data: bytes, max_side: int = 1280) -> Image.Image:
    """Открывает картинку, приводит к RGB и уменьшает длинную сторону."""
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        return img.copy()


def image_to_jpeg(image: Image.Image, quality: int = 85) -> bytes:
    """Сериализует PIL-картинку в JPEG (для передачи в Ollama)."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()
