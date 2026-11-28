from datetime import datetime

import pytest

from app.schemas.chat import BookingToolArgs
from app.services.booking import BookingService, BookingValidationError


def test_booking_validation_accepts_future_slot() -> None:
    service = BookingService()
    now = datetime(2026, 11, 28, 8, 0)
    args = BookingToolArgs(
        name="Suman",
        email="suman@example.com",
        date="2026-11-29",
        time="14:30",
    )
    validated = service.validate_booking_args(session_id="s1", args=args, now=now)
    assert validated.name == "Suman"
    assert str(validated.email) == "suman@example.com"
    assert validated.date.isoformat() == "2026-11-29"
    assert validated.time.strftime("%H:%M") == "14:30"


def test_booking_validation_rejects_past_slot() -> None:
    service = BookingService()
    now = datetime(2026, 11, 28, 10, 0)
    args = BookingToolArgs(
        name="Suman",
        email="suman@example.com",
        date="2026-11-28",
        time="09:00",
    )
    with pytest.raises(BookingValidationError, match="past"):
        service.validate_booking_args(session_id="s1", args=args, now=now)


def test_booking_validation_rejects_invalid_email() -> None:
    service = BookingService()
    now = datetime(2026, 11, 28, 8, 0)
    args = BookingToolArgs(
        name="Suman",
        email="not-an-email",
        date="2026-11-29",
        time="14:30",
    )
    with pytest.raises(BookingValidationError, match="Invalid booking details"):
        service.validate_booking_args(session_id="s1", args=args, now=now)
