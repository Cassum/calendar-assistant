from __future__ import annotations

from datetime import datetime

from sqlalchemy import BigInteger, Boolean, DateTime, ForeignKey, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from calendar_assistant.db.base import Base

STATUS_PENDING = "pending"
STATUS_SENT = "sent"
STATUS_FAILED = "failed"

# частоты Серии: ежедневно / еженедельно (по дню первого вхождения) / по будням
FREQ_DAILY = "daily"
FREQ_WEEKLY = "weekly"
FREQ_WEEKDAYS = "weekdays"


class User(Base):
    __tablename__ = "users"

    telegram_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    default_reminder_offset_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    owner_telegram_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.telegram_id"), index=True
    )
    title: Mapped[str] = mapped_column(String(255))
    starts_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # override настроек пользователя (None → настройка пользователя/конфиг)
    reminder_offset_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # вхождение Серии; None → одиночное Событие
    series_id: Mapped[int | None] = mapped_column(
        ForeignKey("series.id"), index=True, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    reminders: Mapped[list[Reminder]] = relationship(  # noqa: F821
        back_populates="event", cascade="all, delete-orphan"
    )


class Series(Base):
    """Серия: повторяющееся Событие; вхождения материализуются в events.

    Правится целиком как единая сущность; active=False — догенерация прекращена,
    уже нарезанные вхождения живут своей жизнью (Отмена гасит серию целиком).
    """

    __tablename__ = "series"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    owner_telegram_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.telegram_id"), index=True
    )
    title: Mapped[str] = mapped_column(String(255))
    reminder_offset_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    freq: Mapped[str] = mapped_column(String(16))
    interval: Mapped[int] = mapped_column(Integer, default=1)
    # якорь: момент первого вхождения (aware UTC), его же день недели у weekly
    anchor_starts_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    # до какого момента вхождения уже нарезаны (aware UTC)
    materialized_until: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Reminder(Base):
    __tablename__ = "reminders"
    __table_args__ = (
        Index("ix_reminders_status_fire_at", "status", "fire_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), index=True)
    fire_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(16), default=STATUS_PENDING)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    event: Mapped[Event] = relationship(back_populates="reminders")
