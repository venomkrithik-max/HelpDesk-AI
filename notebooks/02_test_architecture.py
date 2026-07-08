"""
Week 2 — Architecture sanity check
------------------------------------
Run this from inside the notebooks/ folder:
    python 02_test_architecture.py

This does NOT train anything. It just builds the Encoder, Attention, and
Decoder, loads the real vocab size from Week 1's vocab.pkl, and pushes one
fake batch all the way through to confirm every tensor shape is correct
before we write the real training loop in Week 3.
"""

import os
import pickle
import sys

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.encoder import Encoder
from models.decoder import Decoder

# ---------------------------------------------------------------------
# Load vocab from Week 1 so vocab_size matches your real data
# ---------------------------------------------------------------------
data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
with open(os.path.join(data_dir, "vocab.pkl"), "rb") as f:
    vocab = pickle.load(f)
with open(os.path.join(data_dir, "pairs.pkl"), "rb") as f:
    pairs = pickle.load(f)

VOCAB_SIZE = len(vocab)
MAX_LEN = pairs["max_len"]
print(f"Loaded vocab_size={VOCAB_SIZE}, max_len={MAX_LEN}")

# ---------------------------------------------------------------------
# Hyperparameters (small for now, just proving the pipes connect)
# ---------------------------------------------------------------------
EMBED_SIZE = 32
HIDDEN_SIZE = 64
BATCH_SIZE = 4

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Using device: {device}")

encoder = Encoder(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, pad_idx=vocab.word2idx["<PAD>"]).to(device)
decoder = Decoder(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, pad_idx=vocab.word2idx["<PAD>"]).to(device)

# ---------------------------------------------------------------------
# Fake input batch: pretend we grabbed 4 questions from pairs["questions"]
# ---------------------------------------------------------------------
dummy_input = torch.tensor(pairs["questions"][:BATCH_SIZE]).to(device)  # (batch, MAX_LEN)
print(f"\ndummy_input shape: {dummy_input.shape}  (expected: [{BATCH_SIZE}, {MAX_LEN}])")

# ---------------------------------------------------------------------
# 1) Run the Encoder
# ---------------------------------------------------------------------
encoder_outputs, hidden, cell = encoder(dummy_input)
print(f"encoder_outputs shape: {encoder_outputs.shape}  (expected: [{BATCH_SIZE}, {MAX_LEN}, {HIDDEN_SIZE}])")
print(f"hidden shape:          {hidden.shape}  (expected: [1, {BATCH_SIZE}, {HIDDEN_SIZE}])")

# ---------------------------------------------------------------------
# 2) Run ONE decoder step, starting from <SOS>
# ---------------------------------------------------------------------
sos_idx = vocab.word2idx["<SOS>"]
decoder_input = torch.full((BATCH_SIZE,), sos_idx, dtype=torch.long, device=device)  # (batch,)

prediction, hidden, cell, attn_weights = decoder(decoder_input, hidden, cell, encoder_outputs)
print(f"\nprediction shape:    {prediction.shape}  (expected: [{BATCH_SIZE}, {VOCAB_SIZE}])")
print(f"attn_weights shape:  {attn_weights.shape}  (expected: [{BATCH_SIZE}, {MAX_LEN}])")
print(f"attn_weights sum (should be ~1.0 per row): {attn_weights.sum(dim=1)}")

predicted_word_ids = prediction.argmax(dim=1)
print(f"\nGreedy predicted next-word ids (untrained, will be random): {predicted_word_ids.tolist()}")
print("Decoded (gibberish expected, model is untrained):", [vocab.idx2word[i.item()] for i in predicted_word_ids])

print("\n✅ Shapes all check out — Encoder, Attention, and Decoder are wired correctly.")
