"""Audio cleaning and VAD pre-processing in front of Whisper ASR.

Raw harvests (YouTube audio, uploads) arrive with extended silence,
low-frequency rumble, clipping and mixed sample rates. Handed straight to
Whisper, long pauses invite hallucination loops and every silent second
costs inference time. This module runs the three-stage pipeline the
ingestion layer calls before the vendored engine's ``transcribe_audio``:

1. **Format normalization** — ffmpeg decodes any container to 16 kHz,
   mono, PCM 16-bit WAV (the rate Whisper resamples to internally anyway).
2. **Signal cleanup** — an 80 Hz high-pass filter removes DC offset and
   rumble; RMS loudness normalization brings the level toward a target
   under a hard peak ceiling.
3. **VAD slicing** — an adaptive energy VAD finds speech frames and the
   buffer is rebuilt from speech runs, dropping non-speech pauses longer
   than 0.5 s (shorter pauses and padding are kept, so word onsets survive).

The result is one speech-dense WAV, not one ASR call per region: Whisper's
own long-form handling keeps cross-sentence context, and concatenating
per-chunk transcripts would lose it. Every failure path returns
``{"ok": False, ...}`` so the caller can transcribe the original file —
pre-processing is an optimization, never a new point of failure.
"""

from __future__ import annotations

import logging
import math
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal

logger = logging.getLogger("talos.core.audio.preprocessing")

#: Whisper's internal sample rate; decoding to it here avoids a second resample.
SAMPLE_RATE = 16_000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

#: Speech fundamentals start around 85 Hz; everything below is rumble.
HIGHPASS_HZ = 80.0
#: RMS target and peak ceiling for loudness normalization.
TARGET_RMS_DBFS = -20.0
PEAK_CEILING_DBFS = -1.0
#: A very quiet recording must not have its noise floor amplified into speech.
MAX_BOOST_DB = 12.0

#: A frame below this level is silence regardless of the speech gate.
MIN_SPEECH_DBFS = -50.0
#: Frames within this range below the loud level count as speech. A
#: peak-relative gate is level-invariant and does not depend on how much
#: silence the file contains — a percentile "noise floor" lands on speech
#: itself in a speech-dense recording and pushes the threshold above it.
SPEECH_DYNAMIC_RANGE_DB = 40.0
#: The loud level is a high percentile, not the maximum, so one clipped
#: frame cannot define the gate for the whole file.
LOUD_PERCENTILE = 95.0

#: Non-speech runs longer than this are removed; shorter pauses are kept.
SILENCE_REMOVAL_SECONDS = 0.5
#: Context kept on each side of a speech run so word onsets are not clipped.
SPEECH_PADDING_SECONDS = 0.2

DECODE_TIMEOUT_SECONDS = 600


def _rms_dbfs(samples: np.ndarray) -> float:
    """RMS level in dBFS (0 dBFS = full scale); -inf for digital silence."""
    if samples.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20.0 * math.log10(rms) if rms > 0.0 else float("-inf")


def highpass_filter(samples: np.ndarray,
                    sample_rate: int = SAMPLE_RATE,
                    cutoff_hz: float = HIGHPASS_HZ) -> np.ndarray:
    """Second-order Butterworth high-pass at ``cutoff_hz``.

    Removes DC offset and low-frequency rumble (HVAC, handling noise). The
    filter's startup transient lasts a few milliseconds and the output is
    only ever fed to ASR, so zero initial conditions are sufficient.
    """
    if samples.size == 0:
        return samples
    sos = scipy_signal.butter(2, cutoff_hz, btype="highpass",
                              fs=sample_rate, output="sos")
    return scipy_signal.sosfilt(sos, samples).astype(np.float32, copy=False)


def normalize_loudness(samples: np.ndarray,
                       target_dbfs: float = TARGET_RMS_DBFS,
                       peak_ceiling_dbfs: float = PEAK_CEILING_DBFS,
                       max_boost_db: float = MAX_BOOST_DB) -> np.ndarray:
    """Scale toward ``target_dbfs`` RMS without exceeding the peak ceiling.

    The applied gain is the smallest of: what reaches the RMS target, what
    keeps the peak under ``peak_ceiling_dbfs``, and ``max_boost_db``.
    Digital silence is returned untouched (there is no level to normalize).
    """
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    rms_db = _rms_dbfs(samples)
    if peak <= 0.0 or not math.isfinite(rms_db):
        return samples
    peak_db = 20.0 * math.log10(peak)
    gain_db = min(target_dbfs - rms_db, peak_ceiling_dbfs - peak_db,
                  max_boost_db)
    if gain_db == 0.0:
        return samples
    return (samples * (10.0 ** (gain_db / 20.0))).astype(np.float32)


def _frame_levels(samples: np.ndarray,
                  frame_samples: int = FRAME_SAMPLES) -> np.ndarray:
    """RMS dBFS per non-overlapping frame (trailing partial frame dropped)."""
    if samples.size < frame_samples:
        return np.array([], dtype=np.float32)
    n_frames = samples.size // frame_samples
    frames = samples[:n_frames * frame_samples].reshape(n_frames, frame_samples)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    return (20.0 * np.log10(np.maximum(rms, 1e-12))).astype(np.float32)


def detect_speech_regions(samples: np.ndarray,
                          sample_rate: int = SAMPLE_RATE,
                          frame_ms: int = FRAME_MS,
                          loud_percentile: float = LOUD_PERCENTILE,
                          dynamic_range_db: float = SPEECH_DYNAMIC_RANGE_DB,
                          min_speech_dbfs: float = MIN_SPEECH_DBFS
                          ) -> List[Tuple[int, int]]:
    """Sample ranges ``[start, end)`` that carry speech.

    Peak-relative energy VAD: the loud level is a high percentile of frame
    levels, and a frame is speech when it sits within ``dynamic_range_db``
    of it — but never below the absolute ``min_speech_dbfs``, so digital
    silence cannot qualify merely because the whole file is quiet.
    """
    frame_samples = max(1, sample_rate * frame_ms // 1000)
    levels = _frame_levels(samples, frame_samples)
    if levels.size == 0:
        return []
    loud = float(np.percentile(levels, loud_percentile))
    threshold = max(loud - dynamic_range_db, min_speech_dbfs)
    speech = levels >= threshold

    regions: List[Tuple[int, int]] = []
    start_frame: Optional[int] = None
    for index, is_speech in enumerate(speech):
        if is_speech and start_frame is None:
            start_frame = index
        elif not is_speech and start_frame is not None:
            regions.append((start_frame * frame_samples,
                            index * frame_samples))
            start_frame = None
    if start_frame is not None:
        regions.append((start_frame * frame_samples, samples.size))
    return regions


def remove_long_silences(samples: np.ndarray,
                         sample_rate: int = SAMPLE_RATE,
                         max_pause_seconds: float = SILENCE_REMOVAL_SECONDS,
                         padding_seconds: float = SPEECH_PADDING_SECONDS
                         ) -> Optional[np.ndarray]:
    """Rebuild the buffer from speech runs, dropping long non-speech pauses.

    Speech runs separated by no more than ``max_pause_seconds`` are merged
    (a short prosodic pause is part of the speech), each run gets
    ``padding_seconds`` of context, and the runs are concatenated in order.

    Returns ``None`` when no speech is detected at all: the caller must fall
    back to the original file rather than hand ASR an empty buffer.
    """
    regions = detect_speech_regions(samples, sample_rate)
    if not regions:
        return None

    max_pause = int(max_pause_seconds * sample_rate)
    merged: List[Tuple[int, int]] = []
    for start, end in regions:
        if merged and start - merged[-1][1] <= max_pause:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    padding = int(padding_seconds * sample_rate)
    padded: List[Tuple[int, int]] = []
    for start, end in merged:
        start = max(0, start - padding)
        end = min(samples.size, end + padding)
        if padded and start <= padded[-1][1]:
            padded[-1] = (padded[-1][0], end)
        else:
            padded.append((start, end))

    if not padded:
        return None
    out = np.concatenate([samples[start:end] for start, end in padded])
    return out.astype(np.float32, copy=False) if out.size else None


def decode_to_wav(source: Path, destination: Path,
                  sample_rate: int = SAMPLE_RATE,
                  timeout: float = DECODE_TIMEOUT_SECONDS) -> None:
    """Decode any ffmpeg-readable container to mono PCM16 WAV.

    ``-vn`` drops cover art, which yt-dlp attaches to mp3 files and ffmpeg
    would otherwise treat as a second (video) stream. Raises ``RuntimeError``
    with ffmpeg's own message; the caller treats that as "skip
    pre-processing", never as an ASR failure.
    """
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le",
        str(destination),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg timed out after {timeout:.0f}s") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip().splitlines()
        raise RuntimeError(detail[-1] if detail
                           else f"ffmpeg exited with {completed.returncode}")


def _read_pcm16_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth(),
                wf.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError("decoded audio is not mono PCM16 at 16 kHz")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _write_pcm16_wav(path: Path, samples: np.ndarray) -> None:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def preprocess_audio(source: str | Path,
                     work_dir: str | Path) -> Dict[str, Any]:
    """Run the full pipeline and write the cleaned WAV into ``work_dir``.

    Returns ``{"ok": True, "path": <wav>, "stats": {...}}`` or
    ``{"ok": False, "error": <reason>, "stats": {...}}``. The caller owns
    ``work_dir`` and its cleanup. Every failure means "hand Whisper the
    original file", never "fail the transcription".
    """
    src = Path(source)
    stats: Dict[str, Any] = {"source": str(src)}
    if not src.is_file():
        return {"ok": False, "error": f"Audio file not found: {src}",
                "stats": stats}

    work = Path(work_dir)
    try:
        work.mkdir(parents=True, exist_ok=True)
        decoded = work / f"{src.stem}_asr16k.wav"
        cleaned = work / f"{src.stem}_clean.wav"
        decode_to_wav(src, decoded)

        samples = _read_pcm16_wav(decoded)
        stats["input_seconds"] = round(samples.size / SAMPLE_RATE, 2)

        filtered = highpass_filter(samples)
        normalized = normalize_loudness(filtered)
        stats["gain_db"] = round(_rms_dbfs(normalized) - _rms_dbfs(filtered), 1)

        speech = remove_long_silences(normalized)
        if speech is None or speech.size == 0:
            return {"ok": False, "error": "No speech detected after VAD",
                    "stats": stats}

        _write_pcm16_wav(cleaned, speech)
        stats["output_seconds"] = round(speech.size / SAMPLE_RATE, 2)
        stats["removed_seconds"] = round(stats["input_seconds"]
                                         - stats["output_seconds"], 2)
        logger.info("[asr:preprocess] %s: %.2fs → %.2fs (removed %.2fs, "
                    "gain %+.1f dB)", src.name, stats["input_seconds"],
                    stats["output_seconds"], stats["removed_seconds"],
                    stats["gain_db"])
        return {"ok": True, "path": str(cleaned), "stats": stats}
    except Exception as exc:  # noqa: BLE001 — pre-processing is best-effort
        logger.warning("[asr:preprocess] %s skipped: %s", src.name, exc)
        return {"ok": False, "error": f"Pre-processing skipped: {exc}",
                "stats": stats}
