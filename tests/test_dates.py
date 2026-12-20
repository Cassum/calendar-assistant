from __future__ import annotations

from datetime import UTC, datetime, timedelta

from tzlocal import get_localzone

from calendar_assistant.dates import (
    duration_minutes,
    explicit_offset_minutes,
    extract_event_datetime,
    parse_date_parts,
    parse_event_datetime,
    sanitize_offset,
)

LOCAL = get_localzone()
BASE = datetime(2026, 9, 30, 12, 0)  # среда


def _expect(wall: datetime) -> datetime:
    return wall.replace(tzinfo=LOCAL).astimezone(UTC)


def test_tomorrow_time_ignores_offset_phrase():
    got = extract_event_datetime(
        "Встреча с Иваном завтра в 15:00, напомни за полчаса", now=BASE
    )
    assert got == _expect(datetime(2026, 10, 1, 15, 0))


def test_offset_phrase_first_still_finds_event():
    got = extract_event_datetime(
        "напомни за полчаса о встрече завтра в 15:00", now=BASE
    )
    assert got == _expect(datetime(2026, 10, 1, 15, 0))


def test_relative_days_with_time():
    got = extract_event_datetime("встреча через 2 дня в 10:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 2, 10, 0))


def test_time_only_in_future_today():
    got = extract_event_datetime("встреча в 18:00", now=datetime(2026, 9, 30, 16, 0))
    assert got == _expect(datetime(2026, 9, 30, 18, 0))


def test_time_only_already_past_shifts_to_tomorrow():
    got = extract_event_datetime("встреча в 15:00", now=datetime(2026, 9, 30, 16, 0))
    assert got == _expect(datetime(2026, 10, 1, 15, 0))


def test_weekday_prefers_upcoming():
    got = extract_event_datetime("поставь встречу в пятницу", now=datetime(2026, 9, 30, 16, 0))
    assert got == _expect(datetime(2026, 10, 2, 0, 0))


def test_no_date_returns_none():
    assert extract_event_datetime("привет как дела", now=BASE) is None


def test_only_offset_returns_none():
    assert extract_event_datetime("напомни за полчаса", now=BASE) is None


def test_result_is_aware_utc():
    got = extract_event_datetime("завтра в 15:00", now=BASE)
    assert got is not None
    assert got.tzinfo is not None
    assert got.utcoffset() == timedelta(0)


def test_aware_now_accepted():
    now = BASE.replace(tzinfo=LOCAL)
    got = extract_event_datetime("завтра в 15:00", now=now)
    assert got == _expect(datetime(2026, 10, 1, 15, 0))


def test_tomorrow_with_hour_word():
    # регресс: «в 14 часов» парсер держал за длительность (база +14ч → 02.10 10:18)
    got = extract_event_datetime(
        "покормить котят завтра в 14 часов", now=datetime(2026, 9, 30, 20, 18)
    )
    assert got == _expect(datetime(2026, 10, 1, 14, 0))


def test_hour_word_only_past_time_shifts_to_tomorrow():
    got = extract_event_datetime("встреча в 14 часов", now=datetime(2026, 9, 30, 20, 18))
    assert got == _expect(datetime(2026, 10, 1, 14, 0))


def test_meridian_morning_today():
    got = extract_event_datetime("встреча в 10 утра", now=datetime(2026, 9, 30, 8, 0))
    assert got == _expect(datetime(2026, 9, 30, 10, 0))


def test_meridian_evening_today():
    got = extract_event_datetime("встреча в 9 вечера", now=datetime(2026, 9, 30, 16, 0))
    assert got == _expect(datetime(2026, 9, 30, 21, 0))


def test_duration_through_hours_untouched():
    # «через N часов» — это длительность, её нормализация не трогает
    got = extract_event_datetime(
        "встреча через 14 часов", now=datetime(2026, 9, 30, 20, 18)
    )
    assert got == _expect(datetime(2026, 10, 1, 10, 18))


def test_duration_through_minutes():
    got = extract_event_datetime("напомни про кофе через 10 минут", now=BASE)
    assert got == _expect(datetime(2026, 9, 30, 12, 10))


def test_duration_through_minutes_with_trailing_slash():
    # регресс: «напомни про кофе через 10 минут\» — dateparser не видел фразу,
    # и бот отвечал «Не хватает даты/времени»
    got = extract_event_datetime("напомни про кофе через 10 минут\\", now=BASE)
    assert got == _expect(datetime(2026, 9, 30, 12, 10))


def test_absolute_date_with_time():
    # регресс: «01.10.2026 14:00» — dateparser терял день (давал сегодня)
    got = extract_event_datetime(
        "удали «Встреча» — 01.10.2026 14:00", now=datetime(2026, 10, 2, 0, 10)
    )
    assert got == _expect(datetime(2026, 10, 1, 14, 0))


def test_absolute_date_with_time_before_date():
    got = extract_event_datetime(
        "встреча в 11:00 03.10.2026", now=datetime(2026, 10, 2, 0, 10)
    )
    assert got == _expect(datetime(2026, 10, 3, 11, 0))


def test_absolute_date_without_time_is_midnight():
    got = extract_event_datetime("встреча 15.11.2026", now=datetime(2026, 10, 2, 0, 10))
    assert got == _expect(datetime(2026, 11, 15, 0, 0))


def test_absolute_date_single_digit_day():
    got = extract_event_datetime("покупки 3.10.2026", now=datetime(2026, 10, 2, 0, 10))
    assert got == _expect(datetime(2026, 10, 3, 0, 0))


def test_invalid_absolute_date_falls_back():
    # 31.02.2026 не существует — уходим в общий разбор dateparser:
    # ни дня, ни времени там нет, значит время не выдумываем (его уточнит LLM)
    assert extract_event_datetime("встреча 31.02.2026", now=BASE) is None


def test_absolute_date_in_past_is_not_shifted():
    got = extract_event_datetime(
        "покажи 30.09.2026 22:13", now=datetime(2026, 10, 2, 0, 10)
    )
    assert got == _expect(datetime(2026, 9, 30, 22, 13))


def test_raz_v_days_not_mangled_to_clock():
    # регресс: «раз в 2 дня» меридианный regex переписывал в «раз в 02:00»
    got = extract_event_datetime("тренировка раз в 2 дня в 19:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 2, 19, 0))


def test_raz_v_hours_not_mangled_to_clock():
    # регресс: «раз в 2 часа» часовой regex переписывал в «раз в 02:00»
    got = extract_event_datetime("тренировка раз в 2 часа в 19:00", now=BASE)
    assert got == _expect(datetime(2026, 9, 30, 19, 0))


def test_every_day_phrase_with_time():
    # регресс: «каждый день» dateparser не понимал — дата не извлекалась вовсе
    got = extract_event_datetime("каждый день в 8:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 1, 8, 0))


def test_every_day_phrase_time_later_today():
    got = extract_event_datetime("каждый день в 18:00", now=BASE)
    assert got == _expect(datetime(2026, 9, 30, 18, 0))


def test_daily_word_every_day():
    got = extract_event_datetime("ежедневно в 8:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 1, 8, 0))


def test_every_day_without_time_is_none():
    # ритм назван, время — нет: пусть спрашивает бота
    assert extract_event_datetime("каждый день", now=BASE) is None


def test_plural_weekday_anchors_on_that_weekday():
    # регресс: «по понедельникам» dateparser читал как «сегодня» — якорь ехал не туда
    got = extract_event_datetime("по понедельникам в 13:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 5, 13, 0))


def test_plural_weekday_today_when_time_ahead():
    got = extract_event_datetime("по средам в 18:00", now=BASE)
    assert got == _expect(datetime(2026, 9, 30, 18, 0))


def test_plural_weekday_next_week_when_time_passed():
    got = extract_event_datetime("по средам в 9:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 7, 9, 0))


def test_plural_weekday_without_time_is_midnight():
    got = extract_event_datetime("по пятницам", now=BASE)
    assert got == _expect(datetime(2026, 10, 2, 0, 0))


def test_plural_weekday_every_nominative():
    got = extract_event_datetime("каждые понедельники в 13:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 5, 13, 0))


def test_singular_weekday_unchanged():
    got = extract_event_datetime("каждый понедельник в 13:00", now=BASE)
    assert got == _expect(datetime(2026, 10, 5, 13, 0))


def test_time_only_has_no_date():
    parsed = parse_event_datetime("измени время на 14:30", now=BASE)
    assert parsed.has_date is False
    assert parsed.dt == _expect(datetime(2026, 9, 30, 14, 30))


def test_named_date_has_date():
    parsed = parse_event_datetime("перенеси на пятницу", now=BASE)
    assert parsed.has_date is True


def test_named_date_with_time_has_date():
    parsed = parse_event_datetime("перенеси на пятницу в 14:30", now=BASE)
    assert parsed.has_date is True


def test_plural_weekday_has_date():
    parsed = parse_event_datetime("по понедельникам в 13:00", now=BASE)
    assert parsed.has_date is True


def test_duration_minutes_reads_through_phrase():
    assert duration_minutes("Через 30 минут кофе с коллегой") == 30
    assert duration_minutes("через 2 часа") == 120
    assert duration_minutes("через 3 дня") == 4320
    assert duration_minutes("кофе с коллегой") is None


def test_duration_minutes_reads_word_forms():
    # «через полчаса» — тоже длительность (время события), а не сдвиг
    assert duration_minutes("кофе через полчаса") == 30
    assert duration_minutes("встреча через час") == 60
    assert duration_minutes("встреча через сутки") == 1440


def test_through_phrase_is_not_a_reminder_shift():
    assert explicit_offset_minutes("кофе через полчаса") is None
    assert sanitize_offset("кофе через полчаса", 30) is None
    assert sanitize_offset("кофе через полчаса", 60) is None


def test_explicit_shift_survives_through_phrase():
    # «через 30 минут» + явный «напомни за 10 минут» — сдвиг остаётся
    assert sanitize_offset("через 30 минут кофе, напомни за 10 минут", 10) == 10


def test_offset_equal_to_duration_is_not_a_reminder_shift():
    assert sanitize_offset("Через 30 минут кофе с коллегой", 30) is None
    assert sanitize_offset("через 2 часа встреча", 120) is None


def test_explicit_reminder_shift_survives_duration_phrase():
    assert sanitize_offset("через 30 минут кофе, напомни за 30 минут", 30) == 30
    assert sanitize_offset("через 30 минут кофе, напомни за 10 минут", 10) == 10


def test_offset_without_duration_phrase_kept():
    assert sanitize_offset("завтра в 15:00 напомни за полчаса", 30) == 30
    assert sanitize_offset("завтра в 15:00", None) is None


def test_explicit_offset_parsed_by_code():
    assert explicit_offset_minutes("Завтра в 12:00 обед, напомни за 12 часов") == 720
    assert explicit_offset_minutes("встреча завтра в 15:00, напомни за 30 минут") == 30
    assert explicit_offset_minutes("встреча завтра в 15:00, за час до") == 60
    assert explicit_offset_minutes("встреча завтра в 15:00, напомни за полчаса") == 30
    assert explicit_offset_minutes("встреча завтра в 15:00, напомни за сутки") == 1440


def test_explicit_offset_absent_when_phrase_is_not_a_shift():
    assert explicit_offset_minutes("Через 30 минут кофе с коллегой") is None
    assert explicit_offset_minutes("встреча завтра в 15:00") is None
    assert explicit_offset_minutes("встреча за 3 человека в 15:00") is None


def test_bare_hour_is_a_time():
    # «таблетки в 11» — час без минут: время названо, день нет
    got = extract_event_datetime("таблетки в 11", now=datetime(2026, 9, 30, 9, 0))
    assert got == _expect(datetime(2026, 9, 30, 11, 0))


def test_daily_rhythm_with_bare_hour():
    got = extract_event_datetime(
        "таблетки ежедневно в 11", now=datetime(2026, 9, 30, 9, 0)
    )
    assert got == _expect(datetime(2026, 9, 30, 11, 0))


def test_every_morning_rhythm_with_bare_hour():
    got = extract_event_datetime(
        "каждое утро в 9 тренировка", now=datetime(2026, 9, 30, 7, 0)
    )
    assert got == _expect(datetime(2026, 9, 30, 9, 0))


def test_every_morning_rhythm_next_day_when_time_passed():
    got = extract_event_datetime(
        "каждое утро в 9 тренировка", now=datetime(2026, 9, 30, 10, 0)
    )
    assert got == _expect(datetime(2026, 10, 1, 9, 0))


def test_raz_v_period_is_not_a_bare_hour():
    # регресс: «раз в 2 недели» — частота серии, а не 02:00
    got = extract_event_datetime("раз в 2 недели стендап", now=BASE)
    assert got == _expect(datetime(2026, 10, 14, 12, 0))


def test_absolute_day_in_date_is_not_a_bare_hour():
    parts = parse_date_parts("встреча в 22.10")
    assert parts.clock is None


def test_half_past_is_not_a_bare_hour():
    # «в 3 с половиной» — точное время читает LLM, код не угадывает
    parts = parse_date_parts("встреча в 3 с половиной")
    assert parts.clock is None
    assert parts.has_time is False


def test_day_of_month_in_future():
    # «1-го числа» — ближайший будущий 1-й день месяца, а не прошедший
    got = extract_event_datetime(
        "зарплата 1-го числа в 12:00", now=datetime(2026, 9, 30, 12, 0)
    )
    assert got == _expect(datetime(2026, 10, 1, 12, 0))


def test_day_of_month_next_month_when_passed():
    got = extract_event_datetime(
        "зарплата 1-го числа в 12:00", now=datetime(2026, 10, 21, 23, 43)
    )
    assert got == _expect(datetime(2026, 11, 1, 12, 0))


def test_day_of_month_rolls_over_year():
    got = extract_event_datetime(
        "зарплата 1-го числа в 12:00", now=datetime(2026, 12, 15, 10, 0)
    )
    assert got == _expect(datetime(2027, 1, 1, 12, 0))


def test_day_of_month_same_day_later_time_kept():
    got = extract_event_datetime(
        "зарплата 1-го числа в 12:00", now=datetime(2026, 10, 1, 10, 0)
    )
    assert got == _expect(datetime(2026, 10, 1, 12, 0))

