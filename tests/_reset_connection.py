"""Stand-in for the connection to a worker that has exited."""

from __future__ import annotations


class ResetConnection:
    """Connection to a worker that exited without reading everything sent to it.

    Linux reports this as a reset, where the pipe would otherwise be at its end.
    """

    def send(self, message):
        pass

    def recv(self):
        raise ConnectionResetError

    def close(self):
        pass
