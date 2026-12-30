"""Антиспам-защита VK-ботов (vk_bot и vk_recs_bot).

* debounce нажатий кнопок: повторное нажатие той же кнопки в течение
  VK_BUTTON_DEBOUNCE секунд игнорируется (сообщение не отправляется);
* минимальный интервал VK_MIN_MESSAGE_INTERVAL секунд между сообщениями
  одному пользователю (peer_id);
* VKAPIError[9] (Flood control): пауза отправки VK_FLOOD_PAUSE_SECONDS
  секунд, неудачное сообщение не повторяется сразу;
* VKAPIError[14] (Captcha): отправка сообщений останавливается до
  перезапуска бота;
* любой VKAPIError логируется с кодом и сообщением.
"""

import asyncio
import time

from vkbottle import VKAPIError

from config import (
    VK_BUTTON_DEBOUNCE,
    VK_FLOOD_PAUSE_SECONDS,
    VK_MIN_MESSAGE_INTERVAL,
)

FLOOD_CONTROL_ERROR_CODE = 9
CAPTCHA_ERROR_CODE = 14


def vk_error_code(exc: BaseException) -> int | None:
    """Код VKAPIError (vkbottle хранит его в .code)."""
    for attr in ("code", "error_code"):
        value = getattr(exc, attr, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return None


def vk_error_message(exc: BaseException) -> str:
    """Текст VKAPIError (vkbottle хранит его в .error_msg)."""
    for attr in ("error_msg", "message"):
        value = getattr(exc, attr, None)
        if value:
            return str(value)
    return str(exc)


class VKAntiSpam:
    def __init__(
        self,
        bot_name: str,
        *,
        button_debounce: float = VK_BUTTON_DEBOUNCE,
        min_message_interval: float = VK_MIN_MESSAGE_INTERVAL,
        flood_pause: float = VK_FLOOD_PAUSE_SECONDS,
    ) -> None:
        self.bot_name = bot_name
        self.button_debounce = float(button_debounce)
        self.min_message_interval = float(min_message_interval)
        self.flood_pause = float(flood_pause)
        # (peer_id, action) -> monotonic время последнего нажатия
        self._last_button_at: dict[tuple[int, str], float] = {}
        self._last_sent_at: dict[int, float] = {}
        self._send_locks: dict[int, asyncio.Lock] = {}
        self._flood_until = 0.0
        self._captcha_blocked = False

    def _log(self, text: str) -> None:
        print(f"{self.bot_name}: {text}", flush=True)

    def is_button_debounced(self, peer_id: int, action: str) -> bool:
        """True, если кнопку action у peer_id нажали слишком быстро повторно."""
        now = time.monotonic()
        if len(self._last_button_at) > 10000:
            cutoff = now - self.button_debounce
            for key, ts in list(self._last_button_at.items()):
                if ts < cutoff:
                    self._last_button_at.pop(key, None)
        key = (int(peer_id), str(action))
        last = self._last_button_at.get(key)
        if last is not None and now - last < self.button_debounce:
            self._log(
                f"пропуск повторного нажатия peer={peer_id} "
                f"action={action} через {now - last:.2f} с "
                f"(debounce {self.button_debounce:.1f} с)"
            )
            return True
        self._last_button_at[key] = now
        return False

    def _is_send_blocked(self, peer_id: int) -> bool:
        if self._captcha_blocked:
            self._log(
                f"отправка остановлена после VKAPIError[{CAPTCHA_ERROR_CODE}] "
                f"(Captcha) — сообщение peer={peer_id} не отправлено"
            )
            return True
        now = time.monotonic()
        if self._flood_until > now:
            self._log(
                f"пауза после VKAPIError[{FLOOD_CONTROL_ERROR_CODE}] "
                f"(Flood control): ещё {self._flood_until - now:.1f} с — "
                f"сообщение peer={peer_id} не отправлено"
            )
            return True
        return False

    def handle_error(self, exc: BaseException, context: str = "") -> None:
        """Логирует VKAPIError и включает защитную паузу/остановку."""
        code = vk_error_code(exc)
        message = vk_error_message(exc)
        where = f" ({context})" if context else ""
        self._log(f"VKAPIError[{code}]{where}: {message}")
        if code == FLOOD_CONTROL_ERROR_CODE:
            self._flood_until = max(
                self._flood_until,
                time.monotonic() + self.flood_pause,
            )
            self._log(
                f"Flood control: пауза отправки {self.flood_pause:.0f} с, "
                f"без немедленного повтора"
            )
        elif code == CAPTCHA_ERROR_CODE:
            self._captcha_blocked = True
            self._log(
                "Captcha: отправка сообщений остановлена до перезапуска бота"
            )

    async def send(self, api, peer_id: int, **kwargs) -> bool:
        """Отправляет сообщение с лимитом на peer_id и обработкой ошибок VK.

        kwargs передаются в messages.send (message, keyboard, attachment,
        random_id и т.д.); peer_id подставляется автоматически.
        Возвращает True при успешной отправке.
        """
        peer_id = int(peer_id)
        if self._is_send_blocked(peer_id):
            return False
        lock = self._send_locks.get(peer_id)
        if lock is None:
            lock = asyncio.Lock()
            self._send_locks[peer_id] = lock
        async with lock:
            if self._is_send_blocked(peer_id):
                return False
            last = self._last_sent_at.get(peer_id)
            if last is not None:
                wait = self.min_message_interval - (time.monotonic() - last)
                if wait > 0:
                    await asyncio.sleep(wait)
                    if self._is_send_blocked(peer_id):
                        return False
            try:
                await api.messages.send(peer_id=peer_id, **kwargs)
                return True
            except VKAPIError as exc:
                self.handle_error(exc, f"messages.send peer={peer_id}")
                return False
            except Exception as exc:
                self._log(
                    f"ошибка messages.send peer={peer_id} "
                    f"[{type(exc).__name__}]: {exc}"
                )
                return False
            finally:
                self._last_sent_at[peer_id] = time.monotonic()
