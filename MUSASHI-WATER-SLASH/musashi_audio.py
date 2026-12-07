"""Synthesize a stereo Far-East Zen ambient, rain, katana slash, and water splash WAV."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np


def _band_noise(rng: np.random.Generator, n: int, alpha_low: float, alpha_high: float) -> np.ndarray:
    """Fast 1-pole bandpass-shaped stereo-friendly noise."""
    w = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    # Simple leaky integrators for warm rain/air texture (pure NumPy, zero scipy dependency)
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


def _koto_pluck(freq: float, dur: float, sr: int) -> np.ndarray:
    """Synthesize a warm Japanese koto / shamisen plucked string note."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / sr
    # Attack transient + rich damped harmonics
    env = np.minimum(1.0, t / 0.008) * np.exp(-t * 2.1)
    sig = (
        0.58 * np.sin(2.0 * math.pi * freq * t)
        + 0.28 * np.sin(2.0 * math.pi * freq * 2.0 * t) * np.exp(-t * 1.4)
        + 0.14 * np.sin(2.0 * math.pi * freq * 3.0 * t) * np.exp(-t * 2.8)
        + 0.06 * np.sin(2.0 * math.pi * freq * 4.0 * t) * np.exp(-t * 4.2)
    )
    return (sig * env).astype(np.float32)


def generate_musashi_soundtrack(
    wav_path: Path,
    duration: float = 12.0,
    t_strike: float = 7.8,
    sample_rate: int = 44100,
) -> Path:
    """Generate a stereo 16-bit WAV with rain, Far-East ambient, katana slash, and water splash."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float32) / sample_rate
    rng = np.random.default_rng(42)

    # 1) Soft stereo night rain bed (warm filtered noise, gentle fade-in/out)
    rain_l = _band_noise(rng, n, 0.88, 0.985) * 0.09
    rain_r = _band_noise(rng, n, 0.88, 0.985) * 0.09
    rain_env = np.minimum(1.0, t / 1.2) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 1.0))
    rain_l *= rain_env
    rain_r *= rain_env

    # 2) Deep Far-East Zen drone (D2 = 73.42 Hz, A2 = 110.0 Hz) + breathy shakuhachi fifth
    drone_env = np.minimum(1.0, t / 2.0) * np.minimum(1.0, np.maximum(0.0, (duration - t) / 1.5))
    drone = (
        0.13 * np.sin(2.0 * math.pi * 73.42 * t + 0.15 * np.sin(2.0 * math.pi * 0.25 * t))
        + 0.08 * np.sin(2.0 * math.pi * 110.0 * t)
        + 0.04 * np.sin(2.0 * math.pi * 146.83 * t)
    ) * (0.85 + 0.15 * np.sin(2.0 * math.pi * 0.18 * t)) * drone_env

    left = rain_l + drone
    right = rain_r + drone

    # 3) Sparse Japanese Hirajoshi pentatonic koto notes (D4, Eb4, G4, A4, C5, D5)
    notes = [
        (0.45, 293.66, 3.0, 0.35),   # D4
        (1.85, 311.13, 2.8, 0.65),   # Eb4
        (3.40, 392.00, 3.2, 0.45),   # G4 (entering close-up)
        (4.75, 440.00, 3.2, 0.60),   # A4 (close-up focus)
        (6.20, 311.13, 2.6, 0.40),   # Eb4 (pull back)
        (9.35, 587.33, 3.0, 0.55),   # D5 (calm aftermath)
        (10.25, 440.00, 2.2, 0.45),  # A4 (resolve)
    ]
    for start_s, freq, ndur, pan in notes:
        if start_s >= duration:
            continue
        pluck = _koto_pluck(freq, min(ndur, duration - start_s), sample_rate) * 0.22
        idx0 = int(round(start_s * sample_rate))
        idx1 = min(n, idx0 + len(pluck))
        seg = pluck[: idx1 - idx0]
        left[idx0:idx1] += seg * (1.0 - pan * 0.45)
        right[idx0:idx1] += seg * (0.55 + pan * 0.45)

    # 4) Katana whoosh + subtle cold steel shimmer at t_strike
    if 0.0 <= t_strike < duration - 0.2:
        slash_dur = 0.45
        sn = int(round(slash_dur * sample_rate))
        st = np.arange(sn, dtype=np.float32) / sample_rate
        whoosh_noise = _band_noise(rng, sn, 0.72, 0.95)
        whoosh_env = np.exp(-((st - 0.12) ** 2) / 0.0045) * 0.42
        steel_ring = (
            np.sin(2.0 * math.pi * 2480.0 * st) * 0.045
            + np.sin(2.0 * math.pi * 3720.0 * st) * 0.025
        ) * np.exp(-st * 9.5) * np.minimum(1.0, st / 0.02)
        idx0 = int(round(t_strike * sample_rate))
        idx1 = min(n, idx0 + sn)
        s_len = idx1 - idx0
        slash_sig = (whoosh_noise[:s_len] * whoosh_env[:s_len]) + steel_ring[:s_len]
        left[idx0:idx1] += slash_sig * 1.05
        right[idx0:idx1] += slash_sig * 0.85

    # 5) Water splash impact synced to droplets landing (t_strike + 0.50s)
    t_splash = t_strike + 0.50
    if 0.0 <= t_splash < duration - 0.2:
        sp_dur = 1.4
        sp_n = int(round(sp_dur * sample_rate))
        spt = np.arange(sp_n, dtype=np.float32) / sample_rate
        sp_noise = _band_noise(rng, sp_n, 0.84, 0.96)
        sp_env = np.minimum(1.0, spt / 0.12) * np.exp(-spt * 2.4) * 0.34
        idx0 = int(round(t_splash * sample_rate))
        idx1 = min(n, idx0 + sp_n)
        sp_len = idx1 - idx0
        left[idx0:idx1] += sp_noise[:sp_len] * sp_env[:sp_len] * 1.1
        right[idx0:idx1] += sp_noise[:sp_len] * sp_env[:sp_len] * 0.9

    # Soft limiter & stereo 16-bit PCM write
    stereo = np.stack([np.tanh(left * 1.15), np.tanh(right * 1.15)], axis=-1)
    pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return wav_path
