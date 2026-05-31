import os

import anyio.to_thread
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


THREAD_WORKERS = int(os.getenv("REST_THREAD_WORKERS", "100"))
PROCESS_WORKERS = int(os.getenv("REST_PROCESS_WORKERS", "1"))
DEFAULT_RESPONSE_KB = 2
MAX_RESPONSE_KB = 500
RESPONSE_CHUNKS = 10

app = FastAPI()


class ChatRequest(BaseModel):
    message: str


@app.on_event("startup")
async def configure_thread_pool():
    limiter = anyio.to_thread.current_default_thread_limiter()
    limiter.total_tokens = THREAD_WORKERS


def parse_response_kb(message):
    response_kb = DEFAULT_RESPONSE_KB

    if ":" in message:
        try:
            _payload, response_meta = message.rsplit(":", 1)
            response_kb = int(response_meta)
        except ValueError:
            response_kb = DEFAULT_RESPONSE_KB

    return min(max(response_kb, 1), MAX_RESPONSE_KB)


def response_payload_chunks(response_kb):
    total_bytes = response_kb * 1024
    base_chunk_size = total_bytes // RESPONSE_CHUNKS
    remainder = total_bytes % RESPONSE_CHUNKS

    for index in range(RESPONSE_CHUNKS):
        chunk_size = base_chunk_size + (1 if index < remainder else 0)
        yield "y" * chunk_size


def generate_response(user_message):
    response_kb = parse_response_kb(user_message.strip())
    yield from response_payload_chunks(response_kb)


@app.post("/chat")
def chat(request: ChatRequest):
    return StreamingResponse(
        generate_response(request.message), media_type="text/plain"
    )


if __name__ == "__main__":
    import uvicorn

    if PROCESS_WORKERS > 1:
        uvicorn.run(
            "app:app",
            host="0.0.0.0",
            port=8000,
            log_level="warning",
            workers=PROCESS_WORKERS,
        )
    else:
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
