# Task 3: Music Generation with AI

## Task requirements and where each is done
| Requirement | File |
|---|---|
| Collect MIDI music data to train your AI model (classical, jazz etc.) | `data/midi/`, `preprocess.py` |
| Preprocess the data into note sequences suitable for training (e.g., using `music21`) | `preprocess.py` |
| Build a deep learning model using RNNs (like LSTM) or GANs to learn music patterns | `model.py` (LSTM) |
| Train the model on the dataset to generate new music sequences | `train.py` |
| Convert generated sequences to MIDI and play or save them as audio | `generate.py` |

## How to run (Python 3.10+)
    pip install -r requirements.txt
    python preprocess.py
    python train.py --epochs 50
    python generate.py --play

## Data
Put classical or jazz `.mid` files in `data/midi/` (for example from the MAESTRO
dataset for classical piano). If the folder is empty, the Bach chorales that come
with music21 are used, so the project runs without any download.
Train on one style at a time for clearer results.

## How it works
1. Each piece is reduced to a list of events: the notes sounding together plus their duration.
2. The LSTM reads 32 events and learns to predict the next one at every position.
3. To compose, it starts from a short seed and samples one event at a time.
   A lower `--temperature` is safer and more repetitive; a higher one is more varied.
4. The result is written to `output/generated.mid` and `output/generated.wav`.

## Limitations
All parts are merged into one track, instruments and loudness are not kept, and held
notes may be struck again. Training is much faster on a GPU (e.g. Google Colab).
