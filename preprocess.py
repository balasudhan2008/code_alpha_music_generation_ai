"""Steps 1 and 2: collect MIDI data and turn it into note sequences."""
import argparse
import json
from pathlib import Path

from music21 import converter, corpus


def score_to_tokens(score):
    """Each token is 'pitches_duration', e.g. '60.64.67_0.5' or 'R_1.0'."""
    tokens = []
    for el in score.chordify().flatten().notesAndRests:
        dur = min(round(float(el.duration.quarterLength) * 4) / 4, 4.0)
        if dur <= 0:
            continue
        pitches = "R" if el.isRest else ".".join(
            str(m) for m in sorted({p.midi for p in el.pitches}))
        tokens.append(f"{pitches}_{dur}")
    return tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi_dir", default="data/midi",
                    help="folder with your classical/jazz MIDI files")
    ap.add_argument("--max_files", type=int, default=100)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.midi_dir).rglob("*")
                   if p.suffix.lower() in (".mid", ".midi"))
    if files:
        print(f"Using MIDI files from {args.midi_dir}")
    else:
        print("No MIDI files found, using Bach chorales bundled with music21")
        files = corpus.getComposer("bach")

    pieces = []
    for path in files:
        if len(pieces) >= args.max_files:
            break
        try:
            tokens = score_to_tokens(converter.parse(path))
        except Exception as e:
            print(f"Skipped {path}: {e}")
            continue
        if len(tokens) > 1:
            pieces.append(tokens)
            print(f"[{len(pieces)}] {Path(path).name}: {len(tokens)} events")

    if not pieces:
        raise SystemExit("No usable music found.")
    Path("data/sequences.json").write_text(json.dumps(pieces))
    print("Saved data/sequences.json")


if __name__ == "__main__":
    main()
