"""The one queue every event goes through."""

import heapq

from evbt.events import Event


class ClockError(Exception):
    """An event was pushed for a time that has already passed."""


class EventQueue:
    """Hands out events by time, and events with equal times in the order they were pushed.

    An event's type plays no part in the order.
    """

    def __init__(self) -> None:
        # The push count is unique, so two events are never compared with each other.
        self._heap: list[tuple[int, int, Event]] = []
        self._pushes = 0
        self._now: int | None = None

    @property
    def now(self) -> int | None:
        """The time of the last event popped, or None before the first one."""
        return self._now

    def push(self, event: Event) -> None:
        """Add an event at ``now`` or later. Anything earlier raises ``ClockError``.

        An event at exactly ``now`` comes after those already waiting for that time.
        Before the first pop, any time is accepted.
        """
        if self._now is not None and event.ts < self._now:
            raise ClockError(
                f"{type(event).__name__} at {event.ts} is earlier than now, {self._now}"
            )
        heapq.heappush(self._heap, (event.ts, self._pushes, event))
        self._pushes += 1

    def pop(self) -> Event:
        """Take the next event and move ``now`` to its time. IndexError if there is none."""
        if not self._heap:
            raise IndexError("pop from an empty event queue")
        self._now, _, event = heapq.heappop(self._heap)
        return event

    def peek_ts(self) -> int | None:
        """The time of the next event, or None if there is none. Moves nothing."""
        return self._heap[0][0] if self._heap else None

    def __len__(self) -> int:
        return len(self._heap)
