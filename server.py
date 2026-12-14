"""Local MuScriptor inference bridge for the TuneTrace browser UI."""

from __future__ import annotations

import io
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import pretty_midi
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from muscriptor import TranscriptionModel
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="TuneTrace local transcription")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null", "https://qijinhaocode.github.io", "http://127.0.0.1:8000", "http://localhost:8000", "http://127.0.0.1:8766", "http://localhost:8766"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

MODEL_SIZE = os.environ.get("MUSCRIPTOR_MODEL", "medium")
_model: TranscriptionModel | None = None
_inference_lock = threading.Lock()

PITCH_NAMES = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
MAJOR_PROFILE = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR_PROFILE = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def _correlation(left: list[float], right: list[float]) -> float:
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_norm = math.sqrt(sum((a - left_mean) ** 2 for a in left))
    right_norm = math.sqrt(sum((b - right_mean) ** 2 for b in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def _infer_key(notes: list[dict[str, Any]]) -> tuple[int, str, float] | None:
    pitch_weights = [0.0] * 12
    for note in notes:
        duration = max(0.08, min(4.0, note["end"] - note["start"]))
        pitch_weights[note["pitch"] % 12] += duration
    if not any(pitch_weights):
        return None

    candidates = []
    for tonic in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            shifted_profile = [profile[(pitch - tonic) % 12] for pitch in range(12)]
            candidates.append((_correlation(pitch_weights, shifted_profile), tonic, mode))
    candidates.sort(reverse=True)
    best, second = candidates[0], candidates[1]
    confidence = max(0.0, min(1.0, (best[0] - second[0]) * 4.0))
    return best[1], best[2], confidence


def _diatonic_triads(tonic: int, mode: str) -> list[dict[str, Any]]:
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    chords = []
    for degree in range(7):
        root = (tonic + scale[degree]) % 12
        third = (tonic + scale[(degree + 2) % 7]) % 12
        fifth = (tonic + scale[(degree + 4) % 7]) % 12
        third_interval = (third - root) % 12
        fifth_interval = (fifth - root) % 12
        quality = "major" if (third_interval, fifth_interval) == (4, 7) else (
            "minor" if (third_interval, fifth_interval) == (3, 7) else "diminished"
        )
        roman = ("I", "ii", "iii", "IV", "V", "vi", "vii°")[degree] if mode == "major" else (
            "i", "ii°", "III", "iv", "v", "VI", "VII"
        )[degree]
        symbol = PITCH_NAMES[root] + ("m" if quality == "minor" else "°" if quality == "diminished" else "")
        chords.append({"degree": roman, "symbol": symbol, "tones": (root, third, fifth), "quality": quality})
    return chords


def _normalize_melody_note(
    note: dict[str, Any], tonic: int, mode: str, bar_start: float, beat_seconds: float
) -> dict[str, Any]:
    normalized_pitch = note["pitch"] - tonic
    pitch_class = normalized_pitch % 12
    if mode == "major":
        degree_labels = {0: "1", 2: "2", 4: "3", 5: "4", 7: "5", 9: "6", 11: "7"}
    else:
        degree_labels = {0: "1", 2: "2", 3: "♭3", 5: "4", 7: "5", 8: "♭6", 10: "♭7"}
    chromatic_labels = ("1", "♭2", "2", "♭3", "3", "4", "♭5", "5", "♭6", "6", "♭7", "7")
    octave = math.floor(normalized_pitch / 12) - 1
    return {
        "note": f"{PITCH_NAMES[pitch_class]}{octave}",
        "degree": degree_labels.get(pitch_class, chromatic_labels[pitch_class]),
        "start": round(float(note["start"]), 3),
        "duration": round(float(note["end"] - note["start"]), 3),
        "beat": round((float(note["start"]) - bar_start) / beat_seconds + 1, 2),
        "duration_beats": round((float(note["end"]) - float(note["start"])) / beat_seconds, 2),
    }


def infer_harmony(
    notes: list[dict[str, Any]], tempo: int, meter: str
) -> dict[str, Any]:
    key = _infer_key(notes)
    if key is None:
        return {"key": None, "chords": []}

    tonic, mode, key_confidence = key
    key_info = {
        "tonic": PITCH_NAMES[tonic],
        "mode": mode,
        "label": f"{PITCH_NAMES[tonic]} {'大调' if mode == 'major' else '小调'}",
        "confidence": round(key_confidence, 2),
    }
    if tempo <= 0:
        return {"key": key_info, "chords": []}

    try:
        numerator, denominator = (int(part) for part in meter.split("/", 1))
        if numerator <= 0 or denominator <= 0:
            raise ValueError
    except (ValueError, AttributeError):
        numerator, denominator = 4, 4
    beat_seconds = 60.0 / tempo * 4.0 / denominator
    bar_seconds = beat_seconds * numerator
    duration = max(note["end"] for note in notes)
    chords = _diatonic_triads(tonic, mode)
    scale_pitches = {(tonic + step) % 12 for step in (MAJOR_SCALE if mode == "major" else MINOR_SCALE)}
    bars = []

    for bar_index in range(math.ceil(duration / bar_seconds)):
        bar_start = bar_index * bar_seconds
        bar_end = bar_start + bar_seconds
        evidence = []
        total_weight = 0.0
        for note in notes:
            overlap = max(0.0, min(note["end"], bar_end) - max(note["start"], bar_start))
            if overlap <= 0:
                continue
            beat_position = (note["start"] - bar_start) / beat_seconds
            nearest_beat = round(beat_position)
            accent = 1.25 if abs(beat_position - nearest_beat) < 0.16 else 0.82
            weight = overlap * accent
            evidence.append((note["pitch"] % 12, weight))
            total_weight += weight
        if not evidence or total_weight <= 0:
            continue

        scored = []
        for chord in chords:
            root, third, fifth = chord["tones"]
            score = 0.0
            for pitch, weight in evidence:
                if pitch == root:
                    score += weight * 1.25
                elif pitch == third:
                    score += weight * 1.16
                elif pitch == fifth:
                    score += weight
                elif pitch in scale_pitches:
                    score += weight * 0.30
                else:
                    score -= weight * 0.15
            scored.append((score, chord))
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_chord = scored[0]
        second_score = scored[1][0]
        confidence = max(0.0, min(1.0, (best_score - second_score) / total_weight))
        melody = [
            _normalize_melody_note(note, tonic, mode, bar_start, beat_seconds)
            for note in notes
            if bar_start <= note["start"] < bar_end
        ]
        bars.append({
            "bar": bar_index + 1,
            "start": round(bar_start, 3),
            "end": round(min(bar_end, duration), 3),
            "degree": best_chord["degree"],
            "symbol": best_chord["symbol"],
            "confidence": round(confidence, 2),
            "notes": melody,
        })
    return {"key": key_info, "chords": bars}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_SIZE}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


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
        track_notes = [
            {
                "pitch": int(note.pitch),
                "start": float(note.start),
                "end": float(note.end),
                "velocity": int(note.velocity),
            }
            for note in sorted(instrument.notes, key=lambda item: item.start)
        ]
        track = {
            "name": name,
            "program": int(instrument.program),
            "is_drum": bool(instrument.is_drum),
            "notes": track_notes,
            "key": None,
            "chords": [],
        }
        if not instrument.is_drum:
            track.update(infer_harmony(track_notes, tempo, meter))
        tracks.append(track)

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
