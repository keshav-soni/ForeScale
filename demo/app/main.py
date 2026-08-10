"""Small CPU-bound demo API used as the scaling target."""

from __future__ import annotations

import math
import os
import time

from fastapi import FastAPI


app = FastAPI(title="Demo API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "pod": os.getenv("HOSTNAME", "local")}


@app.get("/work")
def work(iterations: int = 180_000) -> dict[str, float]:
    start = time.perf_counter()
    total = 0.0
    for value in range(iterations):
        total += math.sqrt(value % 997)
    return {"duration_ms": round((time.perf_counter() - start) * 1000, 2), "checksum": round(total, 2)}
