"""Step 4: train the model on the note sequences."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MusicLSTM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seq_len", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.002)
    args = ap.parse_args()

    pieces = json.loads(Path("data/sequences.json").read_text())
    vocab = sorted({t for p in pieces for t in p})
    index = {t: i for i, t in enumerate(vocab)}

    # Input is a window of events; target is the same window shifted by one.
    windows = []
    for piece in pieces:
        ids = [index[t] for t in piece]
        for i in range(0, len(ids) - args.seq_len, 4):
            windows.append(ids[i:i + args.seq_len + 1])
    if not windows:
        raise SystemExit("Pieces are too short. Lower --seq_len or add more MIDI files.")

    data = torch.tensor(windows)
    loader = DataLoader(TensorDataset(data[:, :-1], data[:, 1:]),
                        batch_size=args.batch_size, shuffle=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MusicLSTM(len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    print(f"{len(windows)} training windows, {len(vocab)} unique events, on {device}")

    Path("checkpoints").mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = loss_fn(logits.reshape(-1, len(vocab)), y.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(x)
        print(f"Epoch {epoch}/{args.epochs}  loss {total / len(windows):.3f}")
        torch.save({"model": model.state_dict(), "vocab": vocab,
                    "seeds": [p[:16] for p in pieces]}, "checkpoints/model.pt")


if __name__ == "__main__":
    main()
