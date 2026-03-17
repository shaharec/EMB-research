"""In-process SSE pub/sub bus using asyncio Queues."""

import asyncio
from collections import defaultdict
from typing import Any


class SSEManager:
    """
    Connects the metrics POST router to live browser EventSource streams.

    Training → POST /metrics/batch → router calls publish()
    Browser  → GET /stream/{run_id} → subscribes and gets events
    """

    def __init__(self):
        self._queues: dict[str, list[asyncio.Queue]] = defaultdict(list)

    async def subscribe(self, run_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._queues[run_id].append(q)
        return q

    async def unsubscribe(self, run_id: str, q: asyncio.Queue) -> None:
        try:
            self._queues[run_id].remove(q)
        except ValueError:
            pass

    async def publish(self, run_id: str, event: dict[str, Any]) -> None:
        for q in list(self._queues[run_id]):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # Drop for slow consumers


sse_manager = SSEManager()
