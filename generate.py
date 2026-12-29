"""Step 5: generate new music, save it as MIDI and WAV, and optionally play it."""
import argparse
import os
import random
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from music21 import chord, note, stream, tempo

from model import MusicLSTM

RATE = 22050


def parse_token(token):
    pitches, dur = token.split("_")
    return ([] if pitches == "R" else [int(p) for p in pitches.split(".")]), float(dur)


@torch.no_grad()
def generate(model, vocab, seed, length, temperature):
    index = {t: i for i, t in enumerate(vocab)}
    logits, state = model(torch.tensor([[index[t] for t in seed]]))
    result = []
    for _ in range(length):
        probs = torch.softmax(logits[0, -1] / temperature, dim=0)
        nxt = torch.multinomial(probs, 1).item()
        result.append(vocab[nxt])
        logits, state = model(torch.tensor([[nxt]]), state)
    return result


def save_midi(tokens, path, bpm):
    part = stream.Stream([tempo.MetronomeMark(number=bpm)])
    for token in tokens:
        pitches, dur = parse_token(token)
        if not pitches:
            part.append(note.Rest(quarterLength=dur))
        else:
            part.append(chord.Chord(pitches, quarterLength=dur))
    part.write("midi", fp=path)


def save_wav(tokens, path, bpm):
    """A simple built-in synthesiser, so no extra audio software is needed."""
    chunks = []
    for token in tokens:
        pitches, dur = parse_token(token)
        t = np.arange(int(RATE * dur * 60 / bpm)) / RATE
        sound = np.zeros_like(t)
        for p in pitches:
            freq = 440 * 2 ** ((p - 69) / 12)
            sound += np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
        if pitches:
            fade = np.minimum(1, np.minimum(t / 0.01, (t[::-1]) / 0.05))
            sound *= fade * np.exp(-1.5 * t) * 0.6 / (1.3 * len(pitches))
        chunks.append(sound)
    audio = (np.concatenate(chunks) * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(audio.tobytes())


def save_vibe_wav(tokens, path, bpm):
    """Create a polished stereo cinematic/ambient mix from generated tokens."""
    rng = np.random.default_rng(42)
    left_chunks = []
    right_chunks = []

    for i, token in enumerate(tokens):
        pitches, dur = parse_token(token)
        seconds = dur * 60 / bpm
        t = np.arange(int(RATE * seconds)) / RATE
        left = np.zeros_like(t)
        right = np.zeros_like(t)

        if pitches:
            for j, p in enumerate(pitches[:8]):
                freq = 440 * 2 ** ((p - 69) / 12)
                pan = -0.7 + 1.4 * j / max(1, min(len(pitches), 8) - 1)
                oscillation = (
                    np.sin(2 * np.pi * freq * t)
                    + 0.25 * np.sin(2 * np.pi * freq * 2 * t)
                    + 0.12 * np.sin(2 * np.pi * freq * 0.5 * t)
                )
                envelope = (1 - np.exp(-t * 8)) * np.exp(-t * 0.32)
                level = envelope * 0.075
                left += oscillation * level * (1 - 0.18 * pan)
                right += oscillation * level * (1 + 0.18 * pan)

        # A warm sub-bass pulse follows the generated harmonic centre.
        root = (pitches[0] - 12) if pitches else 36
        root = max(24, min(root, 48))
        bass_freq = 440 * 2 ** ((root - 69) / 12)
        bass = np.sin(2 * np.pi * bass_freq * t)
        bass *= (1 - np.exp(-t * 12)) * np.exp(-t * 1.8) * 0.09
        left += bass
        right += bass

        # Soft cinematic impulses create a gentle beat without overpowering the melody.
        if i % 4 == 0:
            kick_t = np.arange(0, min(seconds, 0.45), 1 / RATE)
            kick = np.sin(2 * np.pi * (52 - 18 * kick_t) * kick_t)
            kick *= np.exp(-kick_t * 14) * 0.16
            kick = kick[:len(t)]
            kick_t = kick_t[:len(kick)]
            left[:len(kick)] += kick
            right[:len(kick)] += kick

        if i % 2 == 1:
            noise_len = min(len(t), int(RATE * 0.055))
            noise = rng.normal(0, 1, noise_len)
            noise *= np.exp(-np.arange(noise_len) / (RATE * 0.018))
            left[:noise_len] += noise * 0.012
            right[:noise_len] += noise * 0.018

        left_chunks.append(left)
        right_chunks.append(right)

    left = np.concatenate(left_chunks)
    right = np.concatenate(right_chunks)

    # Short stereo echoes and a soft low-pass wash give the mix its ambient space.
    left_echo = np.roll(left, int(RATE * 0.29)) * 0.22
    right_echo = np.roll(right, int(RATE * 0.29)) * 0.22
    left_echo[:int(RATE * 0.29)] = 0
    right_echo[:int(RATE * 0.29)] = 0
    left = left + right_echo
    right = right + left_echo

    alpha = 0.022
    for channel in (left, right):
        filtered = np.zeros_like(channel)
        for n in range(1, len(channel)):
            filtered[n] = filtered[n - 1] + alpha * (channel[n] - filtered[n - 1])
        channel[:] = 0.72 * channel + 0.28 * filtered

    fade = int(RATE * 1.5)
    left[:fade] *= np.linspace(0, 1, fade)
    right[:fade] *= np.linspace(0, 1, fade)
    left[-fade:] *= np.linspace(1, 0, fade)
    right[-fade:] *= np.linspace(1, 0, fade)

    peak = max(np.max(np.abs(left)), np.max(np.abs(right)))
    if peak > 0:
        left *= 0.88 / peak
        right *= 0.88 / peak
    stereo = np.column_stack((left, right))
    audio = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(audio.tobytes())


def play(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", path])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--bpm", type=int, default=90)
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--vibe", action="store_true",
                    help="add cinematic stereo pads, sub-bass, soft percussion, and ambient echoes")
    args = ap.parse_args()

    ckpt = torch.load("checkpoints/model.pt", map_location="cpu")
    model = MusicLSTM(len(ckpt["vocab"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokens = generate(model, ckpt["vocab"], random.choice(ckpt["seeds"]),
                      args.length, args.temperature)
    Path("output").mkdir(exist_ok=True)
    save_midi(tokens, "output/generated.mid", args.bpm)
    if args.vibe:
        save_vibe_wav(tokens, "output/generated-vibe.wav", args.bpm)
        wav_path = "output/generated-vibe.wav"
    else:
        save_wav(tokens, "output/generated.wav", args.bpm)
        wav_path = "output/generated.wav"
    print(f"Saved {wav_path}")
    print("Saved output/generated.mid")
    if args.play:
        play(str(Path(wav_path).resolve()))


if __name__ == "__main__":
    main()
