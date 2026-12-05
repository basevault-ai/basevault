from __future__ import annotations

import logging
import socket
from threading import Lock
from typing import TYPE_CHECKING

from openai import Stream

if TYPE_CHECKING:
    from kernel.abstractions import LlmCall, Scheduler

logger = logging.getLogger(__name__)


def _shutdown_stream(stream: Stream) -> None:
    """Shut down the raw TCP socket for a Tinfoil / OpenAI stream.
    Useful for stuck streams that are not properly terminated on close().
    Last tested on tinfoil 0.13.1 + openai 2.32.0 + httpx 0.28.1 + httpcore 1.0.9.
    """
    try:
        # Getting the raw network stream across client libraries:
        #
        # .response (httpx.Response):
        # https://github.com/openai/openai-python/blob/v2.32.0/src/openai/_streaming.py#L38
        #
        # .stream (httpx.SyncByteStream):
        # https://github.com/encode/httpx/blob/0.28.1/httpx/_models.py#L551
        #
        # ._httpcore_stream (httpcore._sync.PoolByteStream):
        # https://github.com/encode/httpx/blob/0.28.1/httpx/_transports/default.py#L123
        #
        # ._stream (httpcore._sync.HTTP11ConnectionByteStream):
        # https://github.com/encode/httpcore/blob/1.0.9/httpcore/_sync/connection_pool.py#L396
        #
        # ._connection (httpcore._sync.HTTP11Connection):
        # https://github.com/encode/httpcore/blob/1.0.9/httpcore/_sync/http11.py#L326
        #
        # ._network_stream (httpcore._sync.SyncStream)
        # https://github.com/encode/httpcore/blob/1.0.9/httpcore/_sync/http11.py#L54
        #
        # ._sock (ssl.SSLSocket)
        # https://github.com/encode/httpcore/blob/1.0.9/httpcore/_backends/sync.py#L122
        sock = stream.response.stream._httpcore_stream._stream._connection._network_stream._sock

        # Shut down socket; wakes the blocked reader thread.
        # Risk: the socket was already reused by the time this functions is called.
        sock.shutdown(socket.SHUT_RDWR)

        # Release stream response state.
        stream.response.close()
    except Exception:
        logger.exception("Unexpected error shutting down stream:")


class CancellationManager:
    def __init__(self):
        self._in_flight_calls: dict[str, Scheduler] = {}
        self._http_streams: dict[str, Stream] = {}
        self._skipped_calls: set[str] = set()
        self._aborted: bool = False
        self._lock: Lock = Lock()

    def register_call(self, call: LlmCall, scheduler: Scheduler) -> bool:
        """Returns whether call should be executed."""
        with self._lock:
            if self._aborted or call.id in self._skipped_calls:
                return False
            self._in_flight_calls[call.id] = scheduler
            return True

    def deregister_call(self, call: LlmCall) -> None:
        with self._lock:
            if call.id in self._in_flight_calls:
                del self._in_flight_calls[call.id]

    def register_http_stream(self, call: LlmCall, stream: Stream) -> None:
        with self._lock:
            # If request is already skipped / aborted, close the stream immediately.
            if self._aborted or call.id in self._skipped_calls:
                stream.response.close()
            self._http_streams[call.id] = stream

    def deregister_http_stream(self, call: LlmCall, stream: Stream) -> None:
        with self._lock:
            if call.id in self._http_streams:
                del self._http_streams[call.id]

    def skip_call(self, id: str) -> None:
        scheduler: Scheduler | None = None
        stream: Stream | None = None
        with self._lock:
            self._skipped_calls.add(id)
            if id in self._in_flight_calls:
                scheduler = self._in_flight_calls[id]
                del self._in_flight_calls[id]
            if id in self._http_streams:
                stream = self._http_streams[id]
                del self._http_streams[id]
        if scheduler:
            scheduler.abort({id}, skip=True)
        if stream:
            _shutdown_stream(stream)

    def is_skipped(self, call: LlmCall) -> bool:
        with self._lock:
            return call.id in self._skipped_calls

    def abort(self) -> None:
        """Aborts all in-flight calls in this env."""
        calls: set[str] = set()
        schedulers: set[Scheduler] = set()
        streams: set[Stream] = set()

        with self._lock:
            if self._aborted:
                return
            self._aborted = True
            calls = set(self._in_flight_calls.keys())
            schedulers = set(self._in_flight_calls.values())
            streams = set(self._http_streams.values())

        for scheduler in schedulers:
            scheduler.abort(calls)
        for stream in streams:
            _shutdown_stream(stream)

    def aborted(self) -> bool:
        return self._aborted
