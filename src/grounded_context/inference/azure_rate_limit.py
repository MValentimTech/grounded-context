"""Azure-local sliding-window rate-limit reservations."""

from __future__ import annotations

from collections import deque
from threading import Lock
from time import perf_counter, sleep
from typing import ClassVar

_RATE_LIMIT_WINDOW_S = 60.0


class AzureLocalRateLimiter:
    """Coordinate process-local Azure TPM and RPM reservations per endpoint/model."""

    _lock: ClassVar[Lock] = Lock()
    _token_reservations_by_target: ClassVar[
        dict[tuple[str, str], deque[tuple[float, int]]]
    ] = {}
    _request_timestamps_by_target: ClassVar[dict[tuple[str, str], deque[float]]] = {}

    def __init__(
        self,
        *,
        base_url: str,
        tokens_per_minute_limit: int | None,
        requests_per_minute_limit: int | None,
        verbose: bool,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._tokens_per_minute_limit = tokens_per_minute_limit
        self._requests_per_minute_limit = requests_per_minute_limit
        self._verbose = verbose

    def _target(self, model: str) -> tuple[str, str]:
        """Build the local rate-limit partition key."""

        return (self._base_url, model.strip())

    @staticmethod
    def _prune_token_reservations(
        reservations: deque[tuple[float, int]],
        *,
        now: float,
    ) -> None:
        """Drop token reservations that already left the rolling minute window."""

        while reservations and now - reservations[0][0] >= _RATE_LIMIT_WINDOW_S:
            reservations.popleft()

    @staticmethod
    def _prune_request_timestamps(
        timestamps: deque[float],
        *,
        now: float,
    ) -> None:
        """Drop request timestamps that already left the rolling minute window."""

        while timestamps and now - timestamps[0] >= _RATE_LIMIT_WINDOW_S:
            timestamps.popleft()

    @staticmethod
    def _required_token_wait_seconds(
        reservations: deque[tuple[float, int]],
        *,
        now: float,
        token_limit: int,
        estimated_tokens: int,
    ) -> float:
        """Return how long the caller must wait before the token budget fits."""

        reserved_tokens = sum(tokens for _, tokens in reservations)
        if reserved_tokens + estimated_tokens <= token_limit:
            return 0.0

        releasable_tokens = reserved_tokens
        for timestamp, tokens in reservations:
            releasable_tokens -= tokens
            if releasable_tokens + estimated_tokens <= token_limit:
                return max(0.0, _RATE_LIMIT_WINDOW_S - (now - timestamp))
        return _RATE_LIMIT_WINDOW_S

    @staticmethod
    def _required_request_wait_seconds(
        timestamps: deque[float],
        *,
        now: float,
        request_limit: int,
    ) -> float:
        """Return how long the caller must wait before one request slot fits."""

        if len(timestamps) + 1 <= request_limit:
            return 0.0
        return max(0.0, _RATE_LIMIT_WINDOW_S - (now - timestamps[0]))

    def reserve(
        self,
        *,
        model: str,
        estimated_tokens: int,
    ) -> tuple[tuple[str, str], tuple[float, int], float]:
        """Reserve one local slot before sending one provider request."""

        token_limit = self._tokens_per_minute_limit
        request_limit = self._requests_per_minute_limit
        if token_limit is None and request_limit is None:
            now = perf_counter()
            return self._target(model), (now, estimated_tokens), now

        target = self._target(model)
        while True:
            now = perf_counter()
            with self._lock:
                token_reservations = self._token_reservations_by_target.setdefault(
                    target,
                    deque(),
                )
                request_timestamps = self._request_timestamps_by_target.setdefault(
                    target,
                    deque(),
                )
                self._prune_token_reservations(token_reservations, now=now)
                self._prune_request_timestamps(request_timestamps, now=now)

                wait_seconds = 0.0
                reserved_tokens = sum(tokens for _, tokens in token_reservations)
                request_count = len(request_timestamps)
                available_tokens = (
                    token_limit - reserved_tokens if token_limit is not None else None
                )

                if token_limit is not None:
                    wait_seconds = max(
                        wait_seconds,
                        self._required_token_wait_seconds(
                            token_reservations,
                            now=now,
                            token_limit=token_limit,
                            estimated_tokens=estimated_tokens,
                        ),
                    )

                if request_limit is not None:
                    wait_seconds = max(
                        wait_seconds,
                        self._required_request_wait_seconds(
                            request_timestamps,
                            now=now,
                            request_limit=request_limit,
                        ),
                    )

                if wait_seconds <= 0.0:
                    token_reservation = (now, estimated_tokens)
                    token_reservations.append(token_reservation)
                    request_timestamps.append(now)
                    return target, token_reservation, now

            if self._verbose:
                print(
                    "[azure] local rate limit wait "
                    f"model={model or '<unknown>'} "
                    f"estimated_tokens={estimated_tokens} "
                    f"available_tokens={available_tokens} "
                    f"requests_in_window={request_count} "
                    f"sleeping {wait_seconds:.1f}s",
                    flush=True,
                )
            sleep(wait_seconds)

    def release(
        self,
        *,
        target: tuple[str, str],
        token_reservation: tuple[float, int],
        request_timestamp: float,
    ) -> None:
        """Release one local reservation when the provider request did not succeed."""

        with self._lock:
            token_reservations = self._token_reservations_by_target.get(target)
            request_timestamps = self._request_timestamps_by_target.get(target)

            if token_reservations is not None:
                try:
                    token_reservations.remove(token_reservation)
                except ValueError:
                    pass
                if not token_reservations:
                    self._token_reservations_by_target.pop(target, None)

            if request_timestamps is not None:
                try:
                    request_timestamps.remove(request_timestamp)
                except ValueError:
                    pass
                if not request_timestamps:
                    self._request_timestamps_by_target.pop(target, None)

    def reconcile(
        self,
        *,
        target: tuple[str, str],
        original_reservation: tuple[float, int],
        actual_tokens: int,
    ) -> None:
        """Adjust one token reservation to the actual provider-reported usage."""

        normalized_actual_tokens = max(1, actual_tokens)
        normalized_reservation = (
            original_reservation[0],
            normalized_actual_tokens,
        )
        with self._lock:
            token_reservations = self._token_reservations_by_target.get(target)
            if token_reservations is None:
                return
            try:
                index = token_reservations.index(original_reservation)
            except ValueError:
                return
            token_reservations[index] = normalized_reservation
