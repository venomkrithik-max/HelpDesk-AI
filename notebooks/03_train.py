"""
Week 3 — Training
--------------------
Run this from inside the notebooks/ folder:
    python3 03_train.py

What this does:
  1. Loads vocab.pkl / pairs.pkl from Week 1.
  2. Builds Encoder + Decoder (Week 2).
  3. Trains with Teacher Forcing: at each decoding step, feeds the REAL
     previous word from the dataset (not the model's own guess) as input
     for predicting the next word. This stops early mistakes from
     compounding and speeds up training a lot.
  4. Tracks loss per epoch and saves a plot to models/loss_curve.png.
  5. Saves trained weights to models/encoder.pth and models/decoder.pth.
  6. Sanity-checks the trained model by greedily decoding (no teacher
     forcing, no cheating) on the training questions, so you can see it
     actually learned something.

This dataset is tiny (8 pairs) on purpose, just to prove the full loop
works end to end. Once this runs cleanly, swap in your bigger dataset.
"""

import os
import pickle
import sys
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.encoder import Encoder
from models.decoder import Decoder

# ---------------------------------------------------------------------
# Load data from Week 1
# ---------------------------------------------------------------------
data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
with open(os.path.join(data_dir, "vocab.pkl"), "rb") as f:
    vocab = pickle.load(f)
with open(os.path.join(data_dir, "pairs.pkl"), "rb") as f:
    pairs = pickle.load(f)

VOCAB_SIZE = len(vocab)
MAX_LEN = pairs["max_len"]
PAD_IDX = vocab.word2idx["<PAD>"]
SOS_IDX = vocab.word2idx["<SOS>"]
EOS_IDX = vocab.word2idx["<EOS>"]

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Using device: {device}")

questions = torch.tensor(pairs["questions"], dtype=torch.long).to(device)
answers = torch.tensor(pairs["answers"], dtype=torch.long).to(device)
print(f"Dataset: {questions.size(0)} pairs | vocab_size={VOCAB_SIZE} | max_len={MAX_LEN}")

# ---------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------
EMBED_SIZE = 64
HIDDEN_SIZE = 128
LEARNING_RATE = 0.005
EPOCHS = 600
PRINT_EVERY = 50

encoder = Encoder(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, pad_idx=PAD_IDX).to(device)
decoder = Decoder(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, pad_idx=PAD_IDX).to(device)

# 'sum' reduction + manual division by non-pad token count = correct
# per-token average loss, and avoids NaN if a timestep is ever all-padding.
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="sum")
encoder_optimizer = optim.Adam(encoder.parameters(), lr=LEARNING_RATE)
decoder_optimizer = optim.Adam(decoder.parameters(), lr=LEARNING_RATE)

# ---------------------------------------------------------------------
# Greedy decode helper (used only for the post-training sanity check,
# NOT during training itself)
# ---------------------------------------------------------------------
def greedy_decode(question_ids, max_len=MAX_LEN):
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        input_tensor = question_ids.unsqueeze(0).to(device)  # (1, seq_len)
        encoder_outputs, hidden, cell = encoder(input_tensor)
        decoder_input = torch.tensor([SOS_IDX], dtype=torch.long, device=device)
        output_ids = []
        for _ in range(max_len):
            prediction, hidden, cell, _ = decoder(decoder_input, hidden, cell, encoder_outputs)
            next_id = prediction.argmax(dim=1).item()
            if next_id == EOS_IDX:
                break
            output_ids.append(next_id)
            decoder_input = torch.tensor([next_id], dtype=torch.long, device=device)
    encoder.train()
    decoder.train()
    return output_ids


# ---------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------
losses = []
start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    encoder_optimizer.zero_grad()
    decoder_optimizer.zero_grad()

    encoder_outputs, hidden, cell = encoder(questions)

    batch_size = questions.size(0)
    decoder_input = torch.full((batch_size,), SOS_IDX, dtype=torch.long, device=device)

    loss = 0
    for t in range(1, MAX_LEN):
        prediction, hidden, cell, _ = decoder(decoder_input, hidden, cell, encoder_outputs)
        loss = loss + criterion(prediction, answers[:, t])
        decoder_input = answers[:, t]  # <-- Teacher Forcing: real word, not the model's guess

    non_pad_tokens = (answers[:, 1:] != PAD_IDX).sum().item()
    loss = loss / non_pad_tokens

    loss.backward()
    encoder_optimizer.step()
    decoder_optimizer.step()

    losses.append(loss.item())

    if epoch == 1 or epoch % PRINT_EVERY == 0:
        print(f"Epoch {epoch:4d}/{EPOCHS} | Loss: {loss.item():.4f}")

elapsed = time.time() - start_time
print(f"\nTraining finished in {elapsed:.1f}s. Final loss: {losses[-1]:.4f}")

# ---------------------------------------------------------------------
# Save weights
# ---------------------------------------------------------------------
models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
torch.save(encoder.state_dict(), os.path.join(models_dir, "encoder.pth"))
torch.save(decoder.state_dict(), os.path.join(models_dir, "decoder.pth"))
print(f"Saved encoder.pth and decoder.pth to {os.path.abspath(models_dir)}")

# ---------------------------------------------------------------------
# Plot + save the loss curve
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss (avg cross-entropy per token)")
plt.title("HelpDesk AI — Training Loss")
plt.grid(True)
plot_path = os.path.join(models_dir, "loss_curve.png")
plt.savefig(plot_path)
print(f"Saved loss curve to {os.path.abspath(plot_path)}")

# ---------------------------------------------------------------------
# Sanity check: greedy decode (no cheating) on the training questions
# ---------------------------------------------------------------------
print("\n--- Sanity check: model's own greedy predictions (no teacher forcing) ---")
for i in range(questions.size(0)):
    pred_ids = greedy_decode(questions[i].cpu())
    predicted_text = vocab.decode(pred_ids)
    actual_text = vocab.decode(answers[i].cpu().tolist())
    question_text = vocab.decode(questions[i].cpu().tolist())
    print(f"Q: {question_text:35} | Predicted: {predicted_text:35} | Actual: {actual_text}")
