"""SSE endpoint for real-time metric streaming during training."""

import asyncio
import json

from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse

from ..services.sse_manager import sse_manager
from ..config import SSE_KEEPALIVE_SEC

router = APIRouter()


@router.get("/{run_id}")
async def stream_run(run_id: str, request: Request):
    async def event_generator():
        q = await sse_manager.subscribe(run_id)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=SSE_KEEPALIVE_SEC)
                    yield {"data": json.dumps(event)}
                except asyncio.TimeoutError:
                    yield {"data": "keepalive"}
        finally:
            await sse_manager.unsubscribe(run_id, q)

    return EventSourceResponse(event_generator())
