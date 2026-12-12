"""Synthesize Song of Storms (Ocarina melody + windmill wind + thunder & rain) WAV."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np


def _band_noise(rng: np.random.Generator, n: int, alpha_low: float, alpha_high: float) -> np.ndarray:
    """Fast 1-pole bandpass-shaped noise using pure NumPy."""
    w = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    y = 0.0
    for i in range(n):
        y = y * alpha_low + w[i] * (1.0 - alpha_low)
        out[i] = y
    if alpha_high > 0.0:
        hp = np.zeros(n, dtype=np.float32)
        prev = 0.0
        for i in range(n):
            prev = prev * alpha_high + out[i] * (1.0 - alpha_high)
            hp[i] = out[i] - prev
        out = hp
    peak = float(np.max(np.abs(out))) + 1e-6
    return out / peak


def _ocarina_note(freq: float, dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a warm breathy Ocarina of Time note with gentle vibrato."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / sr
    attack = np.minimum(1.0, t / 0.035)
    release = np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.06))
    env = attack * release

    vib = 1.0 + 0.006 * np.sin(2.0 * math.pi * 5.2 * t) * np.minimum(1.0, t / 0.12)
    phase = 2.0 * math.pi * np.cumsum(freq * vib) / sr
    tone = (
        0.78 * np.sin(phase)
        + 0.16 * np.sin(2.0 * phase)
        + 0.05 * np.sin(3.0 * phase)
    )
    breath = _band_noise(rng, n, 0.72, 0.94) * 0.045 * np.exp(-t * 4.0)
    return ((tone + breath) * env).astype(np.float32)


def _thunder_clap(dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a dramatic storm thunder crack + rolling sub-bass rumble."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / sr
    sub_freq = 34.0 + 82.0 * np.exp(-t * 11.0)
    sub = np.sin(2.0 * math.pi * sub_freq * t) * np.exp(-t * 1.4) * 0.72
    crack = _band_noise(rng, n, 0.45, 0.88) * np.exp(-t * 5.2) * 0.55
    rumble = _band_noise(rng, n, 0.94, 0.996) * np.exp(-t * 0.85) * 0.48
    return (sub + crack + rumble).astype(np.float32)


def generate_song_of_storms_audio(
    wav_path: Path,
    duration: float = 14.0,
    t_storm: float = 6.8,
    sample_rate: int = 44100,
) -> Path:
    """Generate stereo 16-bit WAV: Ocarina Song of Storms -> thunder & heavy rain."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float32) / sample_rate
    rng = np.random.default_rng(1998)

    # 1) Night wind bed (gradually rises over ~5.5s as storm builds)
    wind_l = _band_noise(rng, n, 0.90, 0.985)
    wind_r = _band_noise(rng, n, 0.90, 0.985)
    storm_ramp = 1.0 / (1.0 + np.exp(-(t - 7.2) * 0.95))
    wind_amp = (0.03 + 0.16 * storm_ramp) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 0.8))
    left = wind_l * wind_amp
    right = wind_r * wind_amp

    # 2) Rain hiss bed (gradual drizzle -> heavy storm)
    rain_l = _band_noise(rng, n, 0.52, 0.92)
    rain_r = _band_noise(rng, n, 0.52, 0.92)
    rain_amp = 0.22 * storm_ramp * np.minimum(1.0, np.maximum(0.0, (duration - t) / 0.8))
    left += rain_l * rain_amp
    right += rain_r * rain_amp

    # 3) Song of Storms Ocarina melody (D minor, 3/4 waltz feel)
    # Phrase 1: D5 - F5 - D6 | D5 - F5 - D6 | E6 - F6 - E6 - F6 - E6 - C6 - A5
    # Phrase 2 (under storm): A5 - D5 - F5 - G5 - A5 | A5 - D5 - F5 - G5 - E5
    melody = [
        # (start_s, freq_hz, dur_s)
        (1.85, 587.33, 0.22),  # D5
        (2.10, 698.46, 0.22),  # F5
        (2.35, 1174.66, 0.68), # D6
        (3.15, 587.33, 0.22),  # D5
        (3.40, 698.46, 0.22),  # F5
        (3.65, 1174.66, 0.68), # D6
        (4.45, 1318.51, 0.36), # E6
        (4.84, 1396.91, 0.18), # F6
        (5.05, 1318.51, 0.18), # E6
        (5.26, 1396.91, 0.18), # F6
        (5.47, 1318.51, 0.18), # E6
        (5.68, 1046.50, 0.18), # C6
        (5.89, 880.00, 0.82),  # A5
        # Storm reprise
        (7.15, 880.00, 0.26),  # A5
        (7.45, 587.33, 0.26),  # D5
        (7.75, 698.46, 0.22),  # F5
        (8.00, 783.99, 0.22),  # G5
        (8.25, 880.00, 0.78),  # A5
        (9.20, 880.00, 0.26),  # A5
        (9.50, 587.33, 0.26),  # D5
        (9.80, 698.46, 0.22),  # F5
        (10.05, 783.99, 0.22), # G5
        (10.30, 659.25, 1.15), # E5
        # Final flourish
        (11.65, 587.33, 0.22), # D5
        (11.90, 698.46, 0.22), # F5
        (12.15, 1174.66, 1.35),# D6
    ]
    for start_s, freq, ndur in melody:
        if start_s >= duration:
            continue
        i0 = int(round(start_s * sample_rate))
        note = _ocarina_note(freq, min(ndur, duration - start_s), sample_rate, rng) * 0.34
        i1 = min(n, i0 + len(note))
        left[i0:i1] += note[: i1 - i0] * 0.92
        right[i0:i1] += note[: i1 - i0] * 0.92
        # Soft stereo echo/reverb tail
        d0 = min(n, i0 + int(0.11 * sample_rate))
        d1 = min(n, d0 + len(note))
        if d1 > d0:
            left[d0:d1] += note[: d1 - d0] * 0.24
            right[d0:d1] += note[: d1 - d0] * 0.28

    # 4) Thunder strikes: distant rumble first, then stronger claps
    for t_hit, amp in [(7.20, 0.30), (9.20, 0.52), (11.40, 0.65)]:
        if t_hit >= duration:
            continue
        i0 = int(round(t_hit * sample_rate))
        clap = _thunder_clap(min(2.8, duration - t_hit), sample_rate, rng) * amp
        i1 = min(n, i0 + len(clap))
        left[i0:i1] += clap[: i1 - i0] * 0.95
        right[i0:i1] += clap[: i1 - i0] * 1.0

    # Soft limiter & 16-bit stereo PCM write
    peak = max(1.0, float(np.max(np.abs(left))), float(np.max(np.abs(right))))
    left = np.tanh(left / peak * 1.15) * 0.92
    right = np.tanh(right / peak * 1.15) * 0.92
    stereo = np.stack([left, right], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path
