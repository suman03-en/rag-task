from datetime import date, datetime, time

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import BookingRecord
from app.schemas.chat import BookingCreate, BookingResponse, BookingToolArgs


class BookingValidationError(ValueError):
    """Raised when interview Booking fields fail format or temporal validation."""


class BookingService:
    """Validates and persists interview Bookings in PostgreSQL."""

    def validate_booking_args(
        self,
        session_id: str,
        args: BookingToolArgs,
        now: datetime | None = None,
    ) -> BookingCreate:
        """Parse and validate Booking fields, rejecting invalid emails or past slots."""
        try:
            parsed_date = date.fromisoformat(args.date.strip())
        except ValueError as exc:
            raise BookingValidationError(
                f"Invalid date '{args.date}'. Expected YYYY-MM-DD."
            ) from exc

        try:
            parsed_time = time.fromisoformat(args.time.strip())
        except ValueError as exc:
            raise BookingValidationError(
                f"Invalid time '{args.time}'. Expected HH:MM in 24-hour format."
            ) from exc

        reference_now = now or datetime.now()
        if datetime.combine(parsed_date, parsed_time) <= reference_now:
            raise BookingValidationError(
                f"Requested slot {parsed_date.isoformat()} {parsed_time.strftime('%H:%M')} "
                "is in the past. Please choose a future date and time."
            )

        try:
            return BookingCreate(
                session_id=session_id,
                name=args.name.strip(),
                email=args.email.strip(),
                date=parsed_date,
                time=parsed_time,
            )
        except ValidationError as exc:
            raise BookingValidationError(f"Invalid booking details: {exc}") from exc

    async def create_booking(
        self,
        db: AsyncSession,
        session_id: str,
        args: BookingToolArgs,
        now: datetime | None = None,
    ) -> BookingResponse:
        """Validate and persist a new Booking in PostgreSQL."""
        validated = self.validate_booking_args(session_id=session_id, args=args, now=now)
        record = BookingRecord(
            session_id=validated.session_id,
            name=validated.name,
            email=str(validated.email),
            date=validated.date,
            time=validated.time,
        )
        db.add(record)
        await db.commit()
        await db.refresh(record)
        return BookingResponse.model_validate(record)

    async def list_bookings(self, db: AsyncSession) -> list[BookingResponse]:
        """Return all persisted Bookings ordered newest first."""
        stmt = select(BookingRecord).order_by(BookingRecord.created_at.desc())
        rows = (await db.execute(stmt)).scalars().all()
        return [BookingResponse.model_validate(row) for row in rows]
