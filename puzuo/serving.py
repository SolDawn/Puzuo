"""Local inference server. The model is owned by a single batching worker."""

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
import os
from pathlib import Path
import secrets
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse


class Batcher:
    def __init__(self, model, size, wait_ms, capacity, max_tokens):
        if size < 1 or capacity < size or wait_ms < 0 or max_tokens < 1:
            raise ValueError(
                "expected positive limits, concurrency >= batch size and nonnegative wait-ms"
            )
        self.model = model
        self.queue: asyncio.Queue[tuple[dict, asyncio.Future, float]] = asyncio.Queue(
            maxsize=capacity
        )
        self.size = size
        self.delay = wait_ms / 1000
        self.max_tokens = max_tokens
        self.start = monotonic()
        self.latency: deque[float] = deque(maxlen=1024)
        self.completed = self.failed = self.batches = self.active = 0

    def metrics(self):
        lat = sorted(self.latency)
        return {
            "model": self.model.name,
            "completed": self.completed,
            "failed": self.failed,
            "batches": self.batches,
            "queued": self.queue.qsize(),
            "active": self.active,
            "throughput": self.completed / max(0.001, monotonic() - self.start),
            "p95_ms": lat[int(0.95 * len(lat))] if lat else None,
            "p50_ms": lat[len(lat) // 2] if lat else None,
        }

    async def submit(self, items):
        if not items:
            raise HTTPException(422, "empty batch")
        if self.active + self.queue.qsize() + len(items) > self.queue.maxsize:
            raise HTTPException(429, "inference queue at capacity")
        futures = []
        for item in items:
            future = asyncio.get_running_loop().create_future()
            self.queue.put_nowait((item, future, monotonic()))
            futures.append(future)
        return await asyncio.gather(*futures)

    async def process(self, batch):
        self.batches += 1
        try:
            results = await asyncio.to_thread(
                self.model.predict_batch,
                [x[0] for x in batch],
                max_batch_size=self.size,
                max_tokens=self.max_tokens,
            )
        except (ValueError, KeyError, TypeError) as exc:
            if len(batch) > 1:
                for item in batch:
                    await self.process([item])
                return
            self.reject(batch, 422, str(exc))
            return
        except Exception:
            self.reject(batch, 500, "prediction failed")
            return
        for (_, future, start), result in zip(batch, results, strict=True):
            self.completed += 1
            self.latency.append(1000 * (monotonic() - start))
            if not future.done():
                future.set_result(result)

    def reject(self, batch, code, detail):
        self.failed += len(batch)
        for _, future, _ in batch:
            if not future.done():
                future.set_exception(HTTPException(code, detail))

    async def run(self):
        while True:
            batch = [await self.queue.get()]
            self.active = 1
            if self.delay and self.size > 1:
                await asyncio.sleep(self.delay)
            while len(batch) < self.size and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            self.active = len(batch)
            await self.process(batch)
            self.active = 0
            for _ in batch:
                self.queue.task_done()


def create_app(
    model, *, batch_size=8, wait_ms=5, concurrency=64, max_tokens=8192, token=""
):
    worker = Batcher(model, batch_size, wait_ms, concurrency, max_tokens)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(worker.run())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Puzuo inference", lifespan=lifespan)

    @app.middleware("http")
    async def authorize(request: Request, call_next):
        if token and not secrets.compare_digest(
            request.headers.get("authorization", "").encode(),
            ("Bearer " + token).encode(),
        ):
            return JSONResponse({"detail": "authentication required"}, 401)
        return await call_next(request)

    @app.get("/health")
    async def health():
        return {"status": "ready", "model": model.name}

    @app.get("/metrics")
    async def metrics():
        return worker.metrics()

    @app.post("/predict")
    async def predict(request: dict):
        """One request with state and questions."""
        return (await worker.submit([request]))[0]

    @app.post("/batch")
    async def batch(requests: list[dict]):
        """Array of requests, returned in input order."""
        return await worker.submit(requests)

    return app


def main(argv=None, *, prog):
    import uvicorn
    from .inference import DecisionModel
    from .models import key_path

    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--wait-ms", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--trust-export-code", action="store_true")
    args = parser.parse_args(argv)
    token = os.environ.get("PUZUO_SERVE_TOKEN", "")
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        parser.error("set PUZUO_SERVE_TOKEN before binding a non-local interface")
    try:
        path = Path(args.model)
        if not (path / "decision_config.json").exists():
            path = key_path("models", args.model) / "export"
        model = DecisionModel(
            path, device=args.device, trust_export_code=args.trust_export_code
        )
        app = create_app(
            model,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            wait_ms=args.wait_ms,
            concurrency=args.concurrency,
            token=token,
        )
        uvicorn.run(app, host=args.host, port=args.port)
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
