"""Synthesize a 20 s music-box waltz arrangement of "Happy Birthday to You".

Timing: beat n of the song falls at t = T0 + n * BEAT seconds.
The video's scene cuts are placed on these beats (see render_video.py).
"""
import sys
import wave

import numpy as np

SR = 44100
DUR = 20.0
T0 = 1.0      # song pickup starts here
BEAT = 0.7    # seconds per beat (~86 BPM, 3/4 waltz)

N = int(SR * DUR)
L = np.zeros(N)
R = np.zeros(N)


def hz(name):
    names = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6,
             "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
    note, octv = name[:-1], int(name[-1])
    midi = 12 * (octv + 1) + names[note]
    return 440.0 * 2 ** ((midi - 69) / 12)


def add(sig, t, pan=0.0, gain=1.0):
    i = int(t * SR)
    if i >= N:
        return
    sig = sig[: N - i] * gain
    lg = np.cos((pan + 1) * np.pi / 4)
    rg = np.sin((pan + 1) * np.pi / 4)
    L[i:i + len(sig)] += sig * lg
    R[i:i + len(sig)] += sig * rg


def music_box(f, length=2.2, bright=1.0):
    t = np.arange(int(SR * length)) / SR
    # celesta / music-box: strong fundamental, a fast-decaying metallic partial
    s = (np.sin(2 * np.pi * f * t) * np.exp(-t * 2.2)
         + 0.35 * bright * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 4.0)
         + 0.18 * bright * np.sin(2 * np.pi * 4.02 * f * t) * np.exp(-t * 9.0)
         + 0.08 * bright * np.sin(2 * np.pi * 6.9 * f * t) * np.exp(-t * 16.0))
    atk = np.minimum(1, t / 0.004)
    return s * atk


def soft_bass(f, length=1.8):
    t = np.arange(int(SR * length)) / SR
    s = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
    env = np.minimum(1, t / 0.012) * np.exp(-t * 2.4)
    return s * env


def pad(freqs, length):
    t = np.arange(int(SR * length)) / SR
    s = np.zeros_like(t)
    for f in freqs:
        for det in (-0.25, 0.25):  # gentle chorus
            ff = f * 2 ** (det / 12 / 10)
            s += np.sin(2 * np.pi * ff * t) + 0.3 * np.sin(2 * np.pi * 2 * ff * t)
    a = 0.35
    env = np.minimum(1, t / a) * np.minimum(1, (length - t) / 0.4).clip(0, 1)
    return s * env / (len(freqs) * 2)


def bt(n):
    return T0 + n * BEAT


# ---- melody (one octave up for music-box sparkle) -----------------------
# (beat, note, beats)
mel = [
    (0, "G5", .75), (.75, "G5", .25), (1, "A5", 1), (2, "G5", 1), (3, "C6", 1), (4, "B5", 2),
    (6, "G5", .75), (6.75, "G5", .25), (7, "A5", 1), (8, "G5", 1), (9, "D6", 1), (10, "C6", 2),
    (12, "G5", .75), (12.75, "G5", .25), (13, "G6", 1), (14, "E6", 1), (15, "C6", 1), (16, "B5", 1), (17, "A5", 1),
    (18, "F6", .75), (18.75, "F6", .25), (19, "E6", 1), (20, "C6", 1), (21, "D6", 1), (22, "C6", 3),
]
for b, n, d in mel:
    f = hz(n)
    add(music_box(f, length=max(1.6, d * BEAT + 1.2)), bt(b), pan=0.0, gain=0.42)
    # soft doubling an octave down for body
    add(music_box(f / 2, length=max(1.4, d * BEAT + 1.0), bright=0.4), bt(b), pan=0.0, gain=0.16)

# ---- waltz accompaniment: bass on 1, chord tones on 2 & 3 ---------------
chords = {
    "C": (["C3"], ["E4", "G4", "C5"]),
    "G7": (["G2"], ["F4", "G4", "B4"]),
    "C7": (["C3"], ["E4", "A#4", "C5"]),
    "F": (["F2"], ["F4", "A4", "C5"]),
}
# bar downbeats and chord per bar
bars = [(1, "C"), (4, "G7"), (7, "G7"), (10, "C"), (13, "C7"), (16, "F"), (19, "C"), (22, "C")]
for i, (b, ch) in enumerate(bars):
    bass, upper = chords[ch]
    add(soft_bass(hz(bass[0])), bt(b), pan=-0.1, gain=0.34)
    if b == 22:
        continue
    for k in (1, 2):
        cname = ch
        if b == 19 and k == 2:  # turnaround to G7 on "to (you)"
            cname = "G7"
        for j, nt in enumerate(chords[cname][1]):
            add(music_box(hz(nt), 1.0, bright=0.5), bt(b + k), pan=-0.35 + 0.35 * j, gain=0.075)
# beat 21 is G7 under "to"
add(soft_bass(hz("G2")), bt(21), pan=-0.1, gain=0.22)

# warm pad under each bar
for i, (b, ch) in enumerate(bars):
    bass, upper = chords[ch]
    length = (3 if b != 22 else 5.0) * BEAT + 0.5
    add(pad([hz(x) / 2 for x in upper], length), bt(b) - 0.05, gain=0.10)
# pad under pickup
add(pad([hz("E3"), hz("G3"), hz("C4")], 1.3), 0.2, gain=0.07)

# ---- intro: rising harp arpeggio ---------------------------------------
for k, nt in enumerate(["C4", "E4", "G4", "C5", "E5", "G5", "C6"]):
    add(music_box(hz(nt), 2.0, bright=0.7), 0.05 + k * 0.11, pan=-0.6 + k * 0.2, gain=0.15)

# ---- finale sparkle: confetti "pop" + descending chime glissando -------
rng = np.random.default_rng(7)
pop_t = bt(22)  # final "you"
nl = int(SR * 0.25)
tn = np.arange(nl) / SR
noise = rng.standard_normal(nl)
# crude high-pass: difference of noise
noise = np.diff(noise, prepend=0) * np.exp(-tn * 28)
add(noise, pop_t - 0.02, pan=0.0, gain=0.05)
for k, nt in enumerate(["C7", "G6", "E6", "C6", "G5", "E6", "G6", "C7"]):
    add(music_box(hz(nt), 1.4, bright=0.3), pop_t + 0.05 + k * 0.07,
        pan=0.7 - 0.2 * k, gain=0.06)

# ---- simple stereo reverb (FFT convolution with decaying noise) --------
def reverb(x, seed, decay=1.6, length=2.2):
    n = int(SR * length)
    t = np.arange(n) / SR
    ir = np.random.default_rng(seed).standard_normal(n) * np.exp(-t * (6.9 / decay))
    ir[: int(SR * 0.012)] = 0
    ir /= np.sqrt(np.sum(ir ** 2))
    m = len(x) + n - 1
    size = 1 << (m - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[: len(x)]
    return y


wet = 0.32
L2 = L + wet * reverb(L, 1)
R2 = R + wet * reverb(R, 2)

mix = np.stack([L2, R2], axis=1)
# fade in/out
t = np.arange(N) / SR
fade = np.minimum(1, t / 0.05) * np.clip((DUR - t) / 1.3, 0, 1)
mix *= fade[:, None]
mix /= np.max(np.abs(mix)) / 0.89  # ~ -1 dBFS peak
pcm = (mix * 32767).astype(np.int16)

out = sys.argv[1] if len(sys.argv) > 1 else "music.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote", out)
