"""FastAPI wrapper that exposes the stub detector service over HTTP."""

from __future__ import annotations

from dataclasses import asdict
from typing import List

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from .detector_service import Detection, DetectorService

app = FastAPI(title="Ground Station Detector Service", version="0.1.0")
_detector = DetectorService()


@app.get("/healthz")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/detect")
async def detect(image: UploadFile = File(...)) -> JSONResponse:
    # The detector stub ignores the actual payload for now; the API keeps the
    # interface stable for future GPU-backed implementations.
    await image.read()
    detections: List[Detection] = _detector.detect(None)
    return JSONResponse({"detections": [asdict(d) for d in detections]})


def run() -> None:
    import uvicorn

    uvicorn.run("ground_station.inference_server:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run()
