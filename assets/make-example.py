#!/usr/bin/env python3
"""Makes example.wav: a synthetic voice (eSpeak NG) in a made-up echoing room with a made-up fan noise.

No recording is used, so the example is free of other people's rights.
Needs numpy and the eSpeak NG library (libespeak-ng1).
"""
import ctypes
import os
import wave

import numpy as np

RATE = 48000
TEXT = ("This is a synthetic voice, in a room that echoes. A fan is running in the background. "
        "Turn up the two knobs, and listen to how the echo and the noise disappear.")


def speak(text):
    lib = ctypes.CDLL("libespeak-ng.so.1")
    rate = lib.espeak_Initialize(2, 0, None, 0)  # 2: hand the sound over, do not play it
    parts = []
    kind = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)

    @kind
    def take(data, count, _):
        if data and count > 0:
            parts.append(np.ctypeslib.as_array(data, (count,)).copy())
        return 0

    lib.espeak_SetSynthCallback(take)
    lib.espeak_SetVoiceByName(b"en-us")
    lib.espeak_SetParameter(1, 150, 0)  # words per minute
    raw = text.encode()
    lib.espeak_Synth(raw, ctypes.c_size_t(len(raw) + 1), 0, 1, 0, 1, None, None)
    lib.espeak_Synchronize()
    return np.concatenate(parts) / 32768.0, rate


def resample(x, a, b):
    n = len(x) * b // a
    f = np.fft.rfft(x)
    out = np.zeros(n // 2 + 1, complex)
    m = min(len(f), len(out))
    out[:m] = f[:m]
    return np.fft.irfft(out, n) * (n / len(x))


def convolve(x, y):
    n = len(x) + len(y) - 1
    size = 1 << n.bit_length()
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(y, size), size)[:n]


def low_pass(x, hz):
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    return np.fft.irfft(np.fft.rfft(x) / np.sqrt(1 + (f / hz) ** 2), len(x))


rng = np.random.default_rng(7)
voice, rate = speak(TEXT)
voice = resample(voice, rate, RATE)
voice = np.concatenate([np.zeros(int(1.2 * RATE)), voice / np.abs(voice).max(), np.zeros(int(0.8 * RATE))])

# The room: noise that dies away by 60 dB in 0.7 seconds, after a short gap.
t = np.arange(int(0.8 * RATE)) / RATE
room = low_pass(rng.standard_normal(len(t)), 5000) * 10 ** (-3 * t / 0.7)
room[: int(0.008 * RATE)] = 0
room /= np.sqrt((room**2).sum())
wet = voice + 0.7 * convolve(voice, room)[: len(voice)]

# The fan: soft rumble and hiss, with a faint hum.
n = np.arange(len(wet)) / RATE
fan = low_pass(rng.standard_normal(len(wet)), 400)
fan = fan / fan.std() + 0.35 * rng.standard_normal(len(wet)) + 0.3 * np.sin(2 * np.pi * 100 * n)
out = wet / np.abs(wet).max() + 0.035 * fan
out *= 0.7 / np.abs(out).max()

with wave.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "example.wav"), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(RATE)
    w.writeframes((out * 32767).astype("<i2").tobytes())
print(f"{len(out) / RATE:.1f} s")
