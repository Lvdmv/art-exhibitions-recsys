"""Защита от запуска нескольких экземпляров VK-бота на одно сообщество.

VK Long Poll не мешает двум процессам с токенами одного сообщества
одновременно получать одни и те же события — тогда бот отвечает дважды.
Здесь занимаем локальный loopback-порт, детерминированно вычисленный по
group_id сообщества. Второй процесс не сможет занять тот же порт и сразу
завершится с понятной ошибкой, а после падения первого сокет освободит ОС.
"""

import hashlib
import os
import socket
import sys
import time

import requests

_LOCK_SOCKET: socket.socket | None = None
_PORT_RANGE_START = 20000
_PORT_RANGE_SIZE = 40000


def configure_stdio() -> None:
    """Делает вывод устойчивым к cp1251/редиректу логов на Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def resolve_group_id(
    token: str,
    api_version: str = "5.199",
    attempts: int = 3,
    timeout: int = 20,
) -> int:
    """Определяет id сообщества по токену через groups.getById.

    VK API периодически отвечает с таймаутом — делаем несколько попыток,
    чтобы бот не падал на старте из-за разового сетевого сбоя.
    """
    last_exc = None
    data = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                "https://api.vk.com/method/groups.getById",
                params={"access_token": token, "v": api_version},
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            break
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                time.sleep(2)
    if data is None:
        raise RuntimeError(
            f"Не удалось определить сообщество по токену VK "
            f"(попыток: {attempts}): {last_exc}"
        ) from last_exc

    if "error" in data:
        error = data["error"]
        message = error.get("error_msg", error)
        raise RuntimeError(f"VK API groups.getById: {message}")

    groups = (data.get("response") or {}).get("groups") or []
    if not groups:
        raise RuntimeError("VK API groups.getById не вернул сообщество")
    return int(groups[0]["id"])


def _lock_port(group_id: int) -> int:
    """Детерминированный порт для блокировки по id сообщества."""
    digest = hashlib.sha256(f"vk_bot_lock:{group_id}".encode()).digest()
    offset = int.from_bytes(digest[:4], "big") % _PORT_RANGE_SIZE
    return _PORT_RANGE_START + offset


def acquire_bot_lock(token: str, bot_name: str) -> int:
    """Занимает loopback-порт сообщества и возвращает его group_id.

    При уже запущенном экземпляре для того же сообщества завершает процесс
    через SystemExit(1), чтобы не плодить дубли ответов.
    """
    global _LOCK_SOCKET

    group_id = resolve_group_id(token)
    port = _lock_port(group_id)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1
            )
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
    except OSError:
        sock.close()
        raise SystemExit(
            f"❌ VK-бот для сообщества {group_id} уже запущен "
            f"({bot_name}, loopback-порт {port}). "
            "Остановите старый процесс перед запуском нового."
        ) from None

    _LOCK_SOCKET = sock
    return group_id
