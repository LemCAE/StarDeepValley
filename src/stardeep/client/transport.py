"""Transport abstractions for C#/Python communication (TCP/NDJSON + future shared memory)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import socket


class Transport(ABC):
    """Abstract bidirectional line/frame transport."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def send_and_receive(self, payload: bytes) -> bytes: ...

    @property
    @abstractmethod
    def connected(self) -> bool: ...


class TcpNdjsonTransport(Transport):
    """Simple, debuggable loopback TCP transport with newline-delimited JSON frames."""

    def __init__(self, host: str = "127.0.0.1", port: int = 17890, timeout: float = 5.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._buffer = bytearray()

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self) -> None:
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self._buffer.clear()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._buffer.clear()

    def send_and_receive(self, payload: bytes) -> bytes:
        if self._sock is None:
            raise ConnectionError("Transport is not connected.")
        self._sock.sendall(payload)
        while True:
            nl = self._buffer.find(b"\n")
            if nl != -1:
                line = bytes(self._buffer[:nl])
                del self._buffer[: nl + 1]
                return line
            chunk = self._sock.recv(65536)
            if not chunk:
                self.close()
                raise ConnectionError("Remote bridge closed the connection.")
            self._buffer.extend(chunk)


class SharedMemoryTransport(Transport):
    """Placeholder interface reserved for future zero-copy optimization after real profiling."""

    def __init__(self, name: str = "stardeep_shm") -> None:
        self.name = name

    @property
    def connected(self) -> bool:
        return False

    def connect(self) -> None:
        raise NotImplementedError(
            "SharedMemoryTransport is reserved for post-benchmark optimization. Use TcpNdjsonTransport."
        )

    def close(self) -> None:
        pass

    def send_and_receive(self, payload: bytes) -> bytes:
        raise NotImplementedError("SharedMemoryTransport is not enabled in Phase 0.")
