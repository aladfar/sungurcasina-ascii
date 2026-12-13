"""Audio decoder, vocal/beat envelope extractor, and mechanical SFX mixer for Billy Bass."""

from __future__ import annotations

import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BillyBassAudioTrack:
    """Extracted per-frame lip-sync/beat curves and mixed soundtrack WAV path."""

    wav_path: Path
    mouth_env: np.ndarray
    beat_env: np.ndarray
    light_pulse: np.ndarray


def _decode_mp3_segment(
    mp3_path: Path,
    offset_sec: float,
    duration_sec: float,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Decode a stereo float32 segment from an MP3/WAV file using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{offset_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(mp3_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg audio decode failed: {err}")
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    n_samples = len(raw) // 2
    if n_samples == 0:
        return np.zeros((int(round(duration_sec * sample_rate)), 2), dtype=np.float32)
    return raw[: n_samples * 2].reshape(n_samples, 2).copy()


def _one_pole_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    """Fast vectorized-friendly 1-pole low-pass filter using FFT for exact band isolation."""
    n = len(x)
    if n == 0:
        return x
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec = np.fft.rfft(x)
    gain = 1.0 / np.sqrt(1.0 + (freqs / max(1.0, cutoff_hz)) ** 4)
    return np.fft.irfft(spec * gain, n=n).astype(np.float32)


def _bandpass_fft(x: np.ndarray, low_hz: float, high_hz: float, sr: int) -> np.ndarray:
    """Zero-phase Butterworth-like FFT bandpass filter for vocal and bass extraction."""
    n = len(x)
    if n == 0:
        return x
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec = np.fft.rfft(x)
    hp = 1.0 / np.sqrt(1.0 + (max(1.0, low_hz) / np.maximum(freqs, 1e-3)) ** 4)
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(low_hz + 1.0, high_hz)) ** 4)
    return np.fft.irfft(spec * hp * lp, n=n).astype(np.float32)


def _synth_button_click(sr: int) -> np.ndarray:
    """Synthesize a tactile plastic push-button click."""
    dur = 0.085
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(7)
    snap = np.sin(2.0 * math.pi * 1450.0 * t) * np.exp(-t * 95.0) * 0.45
    thump = np.sin(2.0 * math.pi * 190.0 * t) * np.exp(-t * 55.0) * 0.50
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32) * np.exp(-t * 140.0) * 0.25
    return (snap + thump + noise).astype(np.float32)


def _synth_servo_whir(dur: float, pitch_start: float, pitch_end: float, sr: int) -> np.ndarray:
    """Synthesize a toy animatronic plastic DC motor/gear servo whir."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / sr
    env = np.minimum(1.0, t / 0.06) * np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.08))
    freq = pitch_start + (pitch_end - pitch_start) * (t / max(1e-3, dur))
    phase = 2.0 * math.pi * np.cumsum(freq) / sr
    motor = (
        0.42 * np.sin(phase)
        + 0.28 * np.sin(phase * 2.0)
        + 0.16 * np.sin(phase * 3.0)
        + 0.12 * np.sin(2.0 * math.pi * 42.0 * t)
    )
    rng = np.random.default_rng(13)
    gear_buzz = rng.normal(0.0, 0.08, size=n).astype(np.float32)
    return ((motor + gear_buzz) * env * 0.26).astype(np.float32)


def _frame_envelope(signal: np.ndarray, sr: int, fps: int, total_frames: int, smooth: float) -> np.ndarray:
    """Compute normalized per-frame RMS envelope with attack/release smoothing."""
    hop = sr / float(fps)
    win = int(round(sr * 0.045))
    raw = np.zeros(total_frames, dtype=np.float32)
    n = len(signal)
    for f in range(total_frames):
        center = int(round(f * hop))
        i0 = max(0, center - win // 2)
        i1 = min(n, center + win // 2)
        if i1 > i0:
            seg = signal[i0:i1]
            raw[f] = float(np.sqrt(np.mean(seg * seg)))
    p95 = float(np.percentile(raw, 96)) if total_frames > 0 else 1.0
    norm = np.clip(raw / max(1e-5, p95), 0.0, 1.0)
    out = np.zeros(total_frames, dtype=np.float32)
    cur = 0.0
    for f in range(total_frames):
        target = float(norm[f])
        alpha = smooth if target < cur else min(0.85, smooth + 0.35)
        cur = cur * (1.0 - alpha) + target * alpha
        out[f] = cur
    return out


def prepare_billy_bass_audio(
    mp3_path: Path,
    wav_out: Path,
    duration: float = 22.0,
    fps: int = 60,
    song_offset: float = 6.2,
    t_button: float = 1.9,
    t_song_start: float = 3.1,
    t_song_end: float = 19.8,
    sample_rate: int = 44100,
) -> BillyBassAudioTrack:
    """Build the mixed Billy Bass audio WAV and per-frame vocal/beat envelopes."""
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    total_samples = int(round(duration * sample_rate))
    total_frames = int(round(duration * fps))

    song_dur = max(0.5, t_song_end - t_song_start)
    song_stereo = _decode_mp3_segment(mp3_path, song_offset, song_dur, sample_rate)

    # Subtle fade-in/out on the song clip so it starts/stops like an animatronic speaker
    ns = len(song_stereo)
    ts = np.arange(ns, dtype=np.float32) / sample_rate
    song_env = np.minimum(1.0, ts / 0.18) * np.minimum(1.0, np.maximum(0.0, (song_dur - ts) / 0.55))
    song_stereo *= song_env[:, None] * 0.88

    mix = np.zeros((total_samples, 2), dtype=np.float32)
    s0 = int(round(t_song_start * sample_rate))
    s1 = min(total_samples, s0 + ns)
    if s1 > s0:
        mix[s0:s1] += song_stereo[: s1 - s0]

    # Analyze mono song placed on full timeline for lip-sync (340-2900 Hz) & beat (55-180 Hz)
    song_mono = np.zeros(total_samples, dtype=np.float32)
    if s1 > s0:
        song_mono[s0:s1] = 0.5 * (song_stereo[: s1 - s0, 0] + song_stereo[: s1 - s0, 1])

    vocal_band = _bandpass_fft(song_mono, 340.0, 2900.0, sample_rate)
    bass_band = _bandpass_fft(song_mono, 55.0, 180.0, sample_rate)

    mouth_env = _frame_envelope(vocal_band, sample_rate, fps, total_frames, smooth=0.42)
    beat_env = _frame_envelope(bass_band, sample_rate, fps, total_frames, smooth=0.28)
    # Sharpen mouth articulation so syllables pop clearly
    mouth_env = np.clip((mouth_env - 0.14) / 0.72, 0.0, 1.0) ** 0.85
    light_pulse = np.clip(beat_env * 0.75 + mouth_env * 0.25, 0.0, 1.0)

    # Mix mechanical push-button click + head-turn servo whirs
    click = _synth_button_click(sample_rate)
    c0 = int(round(t_button * sample_rate))
    c1 = min(total_samples, c0 + len(click))
    if c1 > c0:
        mix[c0:c1, 0] += click[: c1 - c0] * 0.9
        mix[c0:c1, 1] += click[: c1 - c0] * 0.9

    servo_open = _synth_servo_whir(0.85, 195.0, 255.0, sample_rate)
    so0 = int(round((t_button + 0.12) * sample_rate))
    so1 = min(total_samples, so0 + len(servo_open))
    if so1 > so0:
        mix[so0:so1, 0] += servo_open[: so1 - so0]
        mix[so0:so1, 1] += servo_open[: so1 - so0]

    servo_close = _synth_servo_whir(0.85, 240.0, 170.0, sample_rate)
    sc0 = int(round((t_song_end + 0.15) * sample_rate))
    sc1 = min(total_samples, sc0 + len(servo_close))
    if sc1 > sc0:
        mix[sc0:sc1, 0] += servo_close[: sc1 - sc0]
        mix[sc0:sc1, 1] += servo_close[: sc1 - sc0]

    peak = float(np.max(np.abs(mix)))
    if peak > 0.94:
        mix *= 0.94 / peak

    pcm16 = np.clip(mix * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(wav_out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    return BillyBassAudioTrack(
        wav_path=wav_out,
        mouth_env=mouth_env,
        beat_env=beat_env,
        light_pulse=light_pulse,
    )
