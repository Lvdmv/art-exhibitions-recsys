import os
from dotenv import load_dotenv
from vkbottle.bot import Bot, Message
from vkbottle import Keyboard, KeyboardButtonColor, Text
from sqlalchemy import text
from src.database.db import engine
from src.smart_ranker import get_next_recommendations

load_dotenv()
TOKEN = os.getenv("VK_GROUP_TOKEN")

if not TOKEN:
    raise ValueError("Не задан VK_GROUP_TOKEN в .env")

bot = Bot(token=TOKEN)

# Словарь для хранения ID последней выставки для каждого пользователя
last_event_id = {}


async def send_next_event(peer_id):
    recs = get_next_recommendations(limit=1)
    if not recs:
        await bot.api.messages.send(
            peer_id=peer_id,
            message="🎉 Все выставки оценены! Ты молодец.",
            random_id=0
        )
        return

    event = recs[0]
    print(f"DEBUG: Бот получил событие: ID={event['id']}, summary={event.get('summary')}, category={event.get('category')}")
    event_id = event['id']
    title = event['title']
    url = event['url']
    summary = event.get('summary')
    category = event.get('category')
    city = event.get('city')
    start_date = event.get('start_date')

    last_event_id[peer_id] = event_id

    # Формируем красивое сообщение
    text_content = f"{title}\n\n"
    if 'summary' in event and event['summary']:
        text_content += f"{event['summary']}\n\n"

    if 'category' in event and event['category']:
        text_content += f"Категория: {event['category']}\n"

    if 'city' in event and event['city']:
        text_content += f"Город: {event['city']}\n"

    if 'start_date' in event and event['start_date']:
        # Обрезаем время, оставляем только дату
        date_str = str(event['start_date']).split(' ')[0]
        text_content += f"Дата: {date_str}\n"

    text_content += f"\nСсылка: {url}"

    keyboard = Keyboard(one_time=False, inline=False)
    keyboard.add(Text("👍 Лайк", payload={"action": "like", "event_id": event_id}), color=KeyboardButtonColor.POSITIVE)
    keyboard.add(Text("👎 Скип", payload={"action": "skip", "event_id": event_id}), color=KeyboardButtonColor.NEGATIVE)

    await bot.api.messages.send(
        peer_id=peer_id,
        message=text_content,
        keyboard=keyboard.get_json(),
        random_id=0
    )


@bot.on.message(text="/start")
async def start_handler(message: Message):
    await message.answer("Ира, привет! Я буду присылать тебе выставки. Отмечай лучшие 🔥")
    await send_next_event(message.peer_id)


@bot.on.message(text="👍 Лайк")
async def like_button_handler(message: Message):
    event_id = last_event_id.get(message.peer_id)
    print(f"DEBUG: Получен лайк. peer_id={message.peer_id}, event_id={event_id}")

    if event_id:
        try:
            with engine.begin() as conn:
                result = conn.execute(
                    text("UPDATE events SET expert_status = 'liked' WHERE id = :id"),
                    {"id": event_id}
                )
                print(f"DEBUG: Затронуто строк: {result.rowcount}")
        except Exception as e:
            print(f"❌ ОШИБКА SQL: {e}")
    else:
        print("DEBUG: event_id равен None!")

    await message.answer("🔥 Добавлено в избранное!")
    await send_next_event(message.peer_id)


@bot.on.message(text="👎 Скип")
async def skip_button_handler(message: Message):
    event_id = last_event_id.get(message.peer_id)
    print(f"DEBUG: Получен скип. peer_id={message.peer_id}, event_id={event_id}")

    if event_id:
        try:
            with engine.begin() as conn:
                result = conn.execute(
                    text("UPDATE events SET expert_status = 'skipped' WHERE id = :id"),
                    {"id": event_id}
                )
                print(f"DEBUG: Затронуто строк: {result.rowcount}")
        except Exception as e:
            print(f"❌ ОШИБКА SQL: {e}")
    else:
        print("DEBUG: event_id равен None!")

    await message.answer("❌ Пропущено.")
    await send_next_event(message.peer_id)


if __name__ == "__main__":
    print("🚀 VK Бот запущен...")
    bot.run_forever()