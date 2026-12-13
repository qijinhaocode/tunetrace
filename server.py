"""Local MuScriptor inference bridge for the TuneTrace browser UI."""

from __future__ import annotations

import io
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import pretty_midi
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from muscriptor import TranscriptionModel
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="TuneTrace local transcription")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null", "https://qijinhaocode.github.io", "http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

MODEL_SIZE = os.environ.get("MUSCRIPTOR_MODEL", "medium")
_model: TranscriptionModel | None = None
_inference_lock = threading.Lock()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_SIZE}


def get_model() -> TranscriptionModel:
    global _model
    if _model is None:
        _model = TranscriptionModel.load_model(MODEL_SIZE)
    return _model


def midi_to_result(midi_data: bytes, beat_grid: Any | None) -> dict[str, Any]:
    midi = pretty_midi.PrettyMIDI(io.BytesIO(midi_data))
    _, tempi = midi.get_tempo_changes()
    tempo = round(float(beat_grid.bpm)) if beat_grid else (
        round(float(tempi[0])) if len(tempi) else 0
    )
    signature = midi.time_signature_changes[0] if midi.time_signature_changes else None
    meter = (
        f"{beat_grid.beats_per_bar}/4"
        if beat_grid and beat_grid.beats_per_bar
        else f"{signature.numerator}/{signature.denominator}"
        if signature
        else "—"
    )
    tracks = []

    for instrument in midi.instruments:
        if not instrument.notes:
            continue
        name = "Drums" if instrument.is_drum else (
            instrument.name.strip()
            or pretty_midi.program_to_instrument_name(instrument.program)
        )
        tracks.append(
            {
                "name": name,
                "program": int(instrument.program),
                "is_drum": bool(instrument.is_drum),
                "notes": [
                    {
                        "pitch": int(note.pitch),
                        "start": float(note.start),
                        "end": float(note.end),
                        "velocity": int(note.velocity),
                    }
                    for note in sorted(instrument.notes, key=lambda item: item.start)
                ],
            }
        )

    if not tracks:
        raise ValueError("模型没有识别到音符。可以换一段更清晰的音频再试。")

    return {
        "tempo": tempo,
        "meter": meter,
        "duration": float(midi.get_end_time()),
        "tracks": tracks,
    }


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="音频文件为空。")
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="单个音频文件不能超过 100 MB。")

    path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(content)
            path = temp.name
        def infer() -> tuple[bytes, Any | None]:
            with _inference_lock:
                return get_model().transcribe_and_postprocess(path)

        midi_data, beat_grid = await run_in_threadpool(infer)
        return midi_to_result(midi_data, beat_grid)
    except HTTPException:
        raise
    except Exception as exc:  # Return a useful local setup/inference error to the UI.
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if path:
            Path(path).unlink(missing_ok=True)
