from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "salon.db"

# БАЗА ЗНАНЬ САЛОНУ КРАСИ
KNOWLEDGE_BASE = {
    "sleek_straight": {
        "name": "Вирівнювання",
        "procedure_name": "Професійне вирівнювання волосся + термозахист",
        "duration_min": 60,
        "price_uah": 800,
        "master": "Олена Ковальчук",
    },
    "bun": {
        "name": "Пучок",
        "procedure_name": "Вечірній або класичний пучок",
        "duration_min": 60,
        "price_uah": 950,
        "master": "Анна Мельник",
    },
    "braid": {
        "name": "Плетіння / коси",
        "procedure_name": "Художнє плетіння / французькі коси",
        "duration_min": 90,
        "price_uah": 900,
        "master": "Софія Бондаренко",
    },
    "curls": {
        "name": "Локони",
        "procedure_name": "Голлівудські локони / укладка на плойку",
        "duration_min": 60,
        "price_uah": 1000,
        "master": "Анна Мельник",
    },
    "blowout": {
        "name": "Укладка на браш",
        "procedure_name": "Об'ємна салонна укладка на браш",
        "duration_min": 60,
        "price_uah": 750,
        "master": "Олена Ковальчук",
    },
}

# Допоміжний словник: дозволяє шукати послугу і за class_id ("curls"), і за назвою ("Локони")
_NAME_TO_ID = {v["name"].lower(): k for k, v in KNOWLEDGE_BASE.items()}

WORK_START_HOUR = 9   # Салон працює з 09:00
WORK_END_HOUR = 19    # до 19:00


def _resolve_class_id(hairstyle: str) -> str | None:
    # Перетворює class_id або українську назву зачіски у стандартний class_id
    if not hairstyle:
        return None
    key = hairstyle.strip()
    if key in KNOWLEDGE_BASE:
        return key
    return _NAME_TO_ID.get(key.lower())


def _validate_and_normalize_phone(phone: str) -> str:
    # Очищаємо номер від пробілів, дужок та дефісів (наприклад, '+380 99 123-45-67' -> '+380991234567')
    cleaned = re.sub(r"[\s\-\(\)]", "", phone.strip())
    if not re.fullmatch(r"\+380\d{9}", cleaned):
        raise ValueError(
            "Невірний формат телефону! Номер має починатися з +380 та містити ще 9 цифр (наприклад, +380991234567)."
        )
    return cleaned


def init_db() -> None:
    # Створює базу даних salon.db та наповнює каталог послуг із Бази Знань
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS services (
                class_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                procedure_name TEXT NOT NULL,
                duration_min INTEGER NOT NULL,
                price_uah INTEGER NOT NULL,
                master TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS bookings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_name TEXT NOT NULL,
                client_phone TEXT NOT NULL,
                class_id TEXT NOT NULL,
                hairstyle_name TEXT NOT NULL,
                procedure_name TEXT NOT NULL,
                master TEXT NOT NULL,
                booking_date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                duration_min INTEGER NOT NULL,
                price_uah INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        for cid, info in KNOWLEDGE_BASE.items():
            cursor.execute("""
                INSERT OR REPLACE INTO services
                (class_id, name, procedure_name, duration_min, price_uah, master)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (cid, info["name"], info["procedure_name"], info["duration_min"], info["price_uah"], info["master"]))


def get_service_info(hairstyle: str) -> dict | None:
    # Повертає інформацію про послугу за class_id ('curls') або назвою ('Локони')
    cid = _resolve_class_id(hairstyle)
    if not cid:
        return None

    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM services WHERE class_id = ?", (cid,)).fetchone()
    return dict(row) if row else None


def get_all_services() -> list[dict]:
    # Повертає весь прайс-лист (Базу Знань) салону
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM services").fetchall()
    return [dict(r) for r in rows]


def get_available_slots(booking_date: str, hairstyle: str) -> list[str]:
    # Повертає вільні години запису ['09:00', '10:30', ...] на обрану дату
    # з урахуванням тривалості процедури, графіка майстра та поточного часу
    service = get_service_info(hairstyle)
    if not service:
        return []

    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")

    # Якщо обрана дата вже в минулому — вільних слотів немає
    if booking_date < today_str:
        return []

    current_now_min = now.hour * 60 + now.minute if booking_date == today_str else -1

    duration = service["duration_min"]
    master = service["master"]

    with sqlite3.connect(DB_PATH) as conn:
        booked_rows = conn.execute(
            "SELECT start_time, end_time FROM bookings WHERE booking_date = ? AND master = ?",
            (booking_date, master),
        ).fetchall()

    booked_intervals = []
    for start_str, end_str in booked_rows:
        sh, sm = map(int, start_str.split(":"))
        eh, em = map(int, end_str.split(":"))
        booked_intervals.append((sh * 60 + sm, eh * 60 + em))

    available_slots = []
    current_min = WORK_START_HOUR * 60
    end_work_min = WORK_END_HOUR * 60

    while current_min + duration <= end_work_min:
        slot_start = current_min
        slot_end = current_min + duration

        # Пропускаємо слоти на сьогодні, час початку яких уже минув
        if booking_date == today_str and slot_start <= current_now_min:
            current_min += 30
            continue

        is_conflict = any(
            not (slot_end <= b_start or slot_start >= b_end)
            for b_start, b_end in booked_intervals
        )
        if not is_conflict:
            available_slots.append(f"{slot_start // 60:02d}:{slot_start % 60:02d}")

        current_min += 30

    return available_slots


def create_booking(
    client_name: str,
    client_phone: str,
    hairstyle: str,
    booking_date: str,
    start_time: str,
) -> dict:
    # Створює запис у базі даних та повертає готовий талон клієнта
    if not client_name.strip() or not client_phone.strip():
        raise ValueError("Ім'я та телефон клієнта обов'язкові!")

    normalized_phone = _validate_and_normalize_phone(client_phone)

    # Перевіряємо, чи не минули вже обрані дата та час
    booking_start_dt = datetime.strptime(f"{booking_date} {start_time}", "%Y-%m-%d %H:%M")
    if booking_start_dt <= datetime.now():
        raise ValueError("Неможливо створити запис на дату або час, які вже минули!")

    service = get_service_info(hairstyle)
    if not service:
        raise ValueError(f"Невідома категорія зачіски: {hairstyle}")

    if start_time not in get_available_slots(booking_date, service["class_id"]):
        raise ValueError(f"Час {start_time} на {booking_date} вже зайнятий або недоступний!")

    end_time = (booking_start_dt + timedelta(minutes=service["duration_min"])).strftime("%H:%M")

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("""
            INSERT INTO bookings (
                client_name, client_phone, class_id, hairstyle_name, procedure_name,
                master, booking_date, start_time, end_time, duration_min, price_uah
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            client_name.strip(),
            normalized_phone,
            service["class_id"],
            service["name"],
            service["procedure_name"],
            service["master"],
            booking_date,
            start_time,
            end_time,
            service["duration_min"],
            service["price_uah"],
        ))
        booking_id = cursor.lastrowid

    return {
        "booking_id": booking_id,
        "client_name": client_name.strip(),
        "client_phone": normalized_phone,
        "class_id": service["class_id"],
        "hairstyle_name": service["name"],
        "procedure_name": service["procedure_name"],
        "master": service["master"],
        "booking_date": booking_date,
        "start_time": start_time,
        "end_time": end_time,
        "duration_min": service["duration_min"],
        "price_uah": service["price_uah"],
    }


def get_all_bookings() -> list[dict]:
    # Повертає всі записи клієнтів для панелі адміністратора
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM bookings ORDER BY booking_date DESC, start_time ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_booking(booking_id: int) -> bool:
    # Видаляє запис клієнта за його ID (для кабінету адміністратора)
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("DELETE FROM bookings WHERE id = ?", (booking_id,))
        conn.commit()
        return cursor.rowcount > 0


if __name__ == "__main__":
    init_db()
    print("Послуга 'curls':", get_service_info("curls"))
    print("Вільні слоти на 2026-12-10:", get_available_slots("2026-12-10", "curls"))
    ticket = create_booking("Вікторія", "+380991234567", "curls", "2026-12-10", "11:00")
    print("Талон створено:", ticket)
    print("Вільні слоти після запису:", get_available_slots("2026-12-10", "curls"))