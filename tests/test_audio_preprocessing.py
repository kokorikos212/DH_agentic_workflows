"""ASR pre-processing: normalize, clean and strip long pauses before Whisper.

The stage sits in ``talos_src.core.audio.preprocessing`` (this repository —
the vendored engine's ``core.audio`` checkout stays read-only) and is called
from ``transcribe_local_audio``, the single funnel every ASR path uses.

Each stage is a pure array transform, so the tests synthesize signals instead
of shipping audio fixtures. The end-to-end test runs the real ffmpeg decode;
the wiring tests prove the engine receives the cleaned file on success and
the untouched original whenever pre-processing fails.
"""

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from talos_src.core.audio import preprocessing as pp  # noqa: E402

SR = 16_000


def _sine(freq: float, seconds: float, amplitude: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def _db(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20 * np.log10(rms + 1e-12)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = SR) -> None:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _talk_with_gap(gap_seconds: float) -> np.ndarray:
    """1 s of voiced tone, a pause, then 1 s more."""
    return np.concatenate([_sine(440, 1.0), _silence(gap_seconds), _sine(440, 1.0)])


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2 — signal cleanup
# ═══════════════════════════════════════════════════════════════════════════════


class TestHighpass:
    def test_rumble_below_the_cutoff_is_attenuated(self):
        rumble = _sine(40, 1.0, 0.5)
        out = pp.highpass_filter(rumble)
        assert _db(out) < _db(rumble) - 10.0

    def test_speech_band_level_is_preserved(self):
        voice = _sine(1_000, 1.0, 0.5)
        out = pp.highpass_filter(voice)
        assert abs(_db(out) - _db(voice)) < 1.0

    def test_empty_signal_is_returned_unchanged(self):
        empty = np.zeros(0, dtype=np.float32)
        assert pp.highpass_filter(empty).size == 0


class TestLoudnessNormalization:
    def test_quiet_audio_is_boosted_but_capped(self):
        quiet = _sine(440, 1.0, 0.01)  # ≈ -43 dBFS
        out = pp.normalize_loudness(quiet)
        boost = _db(out) - _db(quiet)
        assert 10.0 < boost <= pp.MAX_BOOST_DB + 0.5

    def test_loud_audio_is_brought_under_the_peak_ceiling(self):
        loud = _sine(440, 1.0, 1.4)  # would clip at full scale
        out = pp.normalize_loudness(loud)
        ceiling = 10 ** (pp.PEAK_CEILING_DBFS / 20)
        assert np.max(np.abs(out)) <= ceiling + 1e-6
        assert np.max(np.abs(out)) < np.max(np.abs(loud))

    def test_silence_is_left_alone(self):
        silence = _silence(1.0)
        out = pp.normalize_loudness(silence)
        assert np.array_equal(out, silence)


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 3 — VAD and long-pause removal
# ═══════════════════════════════════════════════════════════════════════════════


class TestSilenceRemoval:
    def test_a_pause_longer_than_the_threshold_is_removed(self):
        audio = _talk_with_gap(1.0)
        out = pp.remove_long_silences(audio)
        assert out is not None
        # 2 s of speech + two 0.2 s padding edges; the 0.96 s gap is gone.
        assert abs(len(out) / SR - 2.44) < 0.15
        assert len(out) < len(audio) - 0.4 * SR

    def test_a_short_pause_is_preserved(self):
        """Only pauses beyond the threshold are stripped: prosodic pauses are
        part of the speech signal and cutting them can clip word onsets."""
        audio = _talk_with_gap(0.2)
        out = pp.remove_long_silences(audio)
        assert out is not None
        assert len(out) == len(audio)

    def test_all_silence_reports_no_speech(self):
        assert pp.remove_long_silences(_silence(2.0)) is None

    def test_padding_keeps_the_onset_of_each_speech_run(self):
        audio = _talk_with_gap(1.0)
        out = pp.remove_long_silences(audio)
        pad = int(pp.SPEECH_PADDING_SECONDS * SR)
        # The output starts with the first speech sample and the padding
        # before it cannot exist (clipped at zero), so the leading block is
        # the first second of tone plus 0.2 s of the removed gap.
        assert np.allclose(out[:SR], audio[:SR])
        assert len(out) >= 2 * SR
        assert pad > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Orchestration — decode, clean, write the speech-dense WAV
# ═══════════════════════════════════════════════════════════════════════════════


class TestPreprocessAudio:
    def test_decodes_cleans_and_strips_pauses(self, tmp_path):
        source = tmp_path / "talk.wav"
        _write_wav(source, _talk_with_gap(1.0))

        res = pp.preprocess_audio(source, tmp_path / "work")

        assert res["ok"] is True
        cleaned = Path(res["path"])
        assert cleaned.exists()
        with wave.open(str(cleaned), "rb") as wf:
            assert wf.getframerate() == pp.SAMPLE_RATE
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            seconds = wf.getnframes() / pp.SAMPLE_RATE
        assert 2.0 < seconds < 2.9
        assert res["stats"]["input_seconds"] == pytest.approx(3.0, abs=0.05)
        assert res["stats"]["removed_seconds"] > 0.4

    def test_missing_source_is_refused(self, tmp_path):
        res = pp.preprocess_audio(tmp_path / "nope.mp3", tmp_path / "work")
        assert res["ok"] is False
        assert "not found" in res["error"].lower()

    def test_undecodable_file_is_refused_without_raising(self, tmp_path):
        source = tmp_path / "notes.mp3"
        source.write_text("this is not audio", encoding="utf-8")
        res = pp.preprocess_audio(source, tmp_path / "work")
        assert res["ok"] is False
        assert res["error"]

    def test_a_silent_file_is_refused_so_the_caller_can_fall_back(self, tmp_path):
        source = tmp_path / "silence.wav"
        _write_wav(source, _silence(3.0))
        res = pp.preprocess_audio(source, tmp_path / "work")
        assert res["ok"] is False
        assert "speech" in res["error"].lower()


# ═══════════════════════════════════════════════════════════════════════════════
# Wiring — transcribe_local_audio hands the cleaned file to the engine
# ═══════════════════════════════════════════════════════════════════════════════


class TestTranscribeLocalAudioWiring:
    def test_the_engine_receives_the_cleaned_file(self, monkeypatch, tmp_path):
        from talos_src.core.ingestion import service

        source = tmp_path / "talk.wav"
        _write_wav(source, _talk_with_gap(1.0))
        seen = {}

        def fake_transcribe(path, model_name="base", language=None, fp16=False):
            seen["path"] = Path(path)
            seen["language"] = language
            return "a transcript"

        monkeypatch.setattr("core.audio.transcribe_audio", fake_transcribe)

        res = service.transcribe_local_audio(str(source), "English")

        assert res["ok"] is True
        assert res["text"] == "a transcript"
        assert seen["path"] != source
        assert seen["path"].name.endswith("_clean.wav")
        assert seen["language"] == "en"
        # The work directory is temporary: it must not outlive the call.
        assert not seen["path"].parent.exists()

    def test_a_preprocessing_failure_passes_the_original_file(
            self, monkeypatch, tmp_path):
        from talos_src.core.ingestion import service

        source = tmp_path / "broken.mp3"
        source.write_bytes(b"not audio at all")
        seen = {}

        def fake_transcribe(path, model_name="base", language=None, fp16=False):
            seen["path"] = Path(path)
            return "a transcript"

        monkeypatch.setattr("core.audio.transcribe_audio", fake_transcribe)

        res = service.transcribe_local_audio(str(source), "English")

        assert res["ok"] is True
        assert seen["path"] == source
