"""Drive one batched decoder step at a time on a single execution thread."""

from collections import deque
from collections.abc import Mapping
from typing import Generic, Protocol, TypeVar

Request = TypeVar("Request", contravariant=True)
State = TypeVar("State")
Result = TypeVar("Result")
Tag = TypeVar("Tag")


class StepDecoder(Protocol[Request, State, Result]):
    """Policy contract for independent requests with stable execution slots.

    A decoder can also provide ``prefill_slots(requests)`` to combine arrivals.
    It receives a slot-to-request mapping and returns a state or an individual
    validation exception for every slot. A shared execution error is fatal.
    """

    @property
    def batch_size(self) -> int:
        """Number of independently writable slots."""
        ...

    def prefill_slot(self, slot: int, request: Request) -> State:
        """Initialize a free slot. Other live slots must survive even on failure."""
        ...

    def decode_step(self, active: Mapping[int, State]) -> dict[int, Result]:
        """Advance live slots once and return only newly completed results."""
        ...


class ContinuousBatcher(Generic[Request, State, Result, Tag]):
    """Admit between steps and return caller tags as soon as their slots finish.

    Call from one thread, including GPU work. Admissions are FIFO. The caller
    bounds outstanding work using the pending count. On a shared execution
    error discard this batcher and its decoder and notify outstanding callers.
    """

    def __init__(self, decoder: StepDecoder[Request, State, Result]) -> None:
        if decoder.batch_size < 1:
            raise ValueError("a decoder must provide at least one slot")
        self.decoder = decoder
        self._waiting: deque[tuple[Tag, Request]] = deque()
        self._states: dict[int, State] = {}
        self._tags: dict[int, Tag] = {}

    @property
    def pending(self) -> int:
        """Number of queued and decoding requests."""
        return len(self._waiting) + len(self._states)

    def submit(self, tag: Tag, request: Request) -> None:
        """Queue a request for the next available slot without doing model work."""
        self._waiting.append((tag, request))

    def step(self) -> list[tuple[Tag, Result | Exception]]:
        """Fill empty slots, advance once, and return completions and individual prefill errors."""
        results: list[tuple[Tag, Result | Exception]] = []
        batch_prefill = getattr(self.decoder, "prefill_slots", None)
        while self._waiting and len(self._states) < self.decoder.batch_size:
            free = (slot for slot in range(self.decoder.batch_size) if slot not in self._states)
            count = min(len(self._waiting), self.decoder.batch_size - len(self._states))
            if count > 1 and batch_prefill is not None:
                arrivals = {next(free): self._waiting.popleft() for _ in range(count)}
                states = batch_prefill({slot: item[1] for slot, item in arrivals.items()})
            else:
                slot = next(free)
                arrivals = {slot: self._waiting.popleft()}
                try:
                    states = {slot: self.decoder.prefill_slot(slot, arrivals[slot][1])}
                except Exception as exc:
                    states = {slot: exc}
            for slot, (tag, _) in arrivals.items():
                state = states[slot]
                if isinstance(state, Exception):
                    results.append((tag, state))
                else:
                    self._states[slot] = state
                    self._tags[slot] = tag
        if not self._states:
            return results
        finished = self.decoder.decode_step(self._states)
        for slot, result in finished.items():
            del self._states[slot]
            results.append((self._tags.pop(slot), result))
        return results
