"""
Loads the trained Encoder/Decoder + vocab once, and exposes a simple
HelpDeskBot.reply(text) -> text function for the Streamlit app (or anything
else) to call.

This is the "inference" version of the greedy_decode logic from
notebooks/03_train.py, packaged so it can be reused outside a script.
"""

import os
import pickle
import sys

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from models.encoder import Encoder
from models.decoder import Decoder
from utils.text_cleaning import clean_text

# Must match EMBED_SIZE / HIDDEN_SIZE used in notebooks/03_train.py,
# otherwise the saved weights won't load into these architectures.
EMBED_SIZE = 64
HIDDEN_SIZE = 128

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")


class HelpDeskBot:
    def __init__(self):
        vocab_path = os.path.join(DATA_DIR, "vocab.pkl")
        pairs_path = os.path.join(DATA_DIR, "pairs.pkl")
        encoder_path = os.path.join(MODELS_DIR, "encoder.pth")
        decoder_path = os.path.join(MODELS_DIR, "decoder.pth")

        for path in (vocab_path, pairs_path, encoder_path, decoder_path):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing {path}. Run notebooks/01_data_preparation.py and "
                    f"notebooks/03_train.py first."
                )

        with open(vocab_path, "rb") as f:
            self.vocab = pickle.load(f)
        with open(pairs_path, "rb") as f:
            self.max_len = pickle.load(f)["max_len"]

        self.pad_idx = self.vocab.word2idx["<PAD>"]
        self.sos_idx = self.vocab.word2idx["<SOS>"]
        self.eos_idx = self.vocab.word2idx["<EOS>"]

        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

        self.encoder = Encoder(len(self.vocab), EMBED_SIZE, HIDDEN_SIZE, pad_idx=self.pad_idx).to(self.device)
        self.decoder = Decoder(len(self.vocab), EMBED_SIZE, HIDDEN_SIZE, pad_idx=self.pad_idx).to(self.device)

        self.encoder.load_state_dict(torch.load(encoder_path, map_location=self.device))
        self.decoder.load_state_dict(torch.load(decoder_path, map_location=self.device))

        self.encoder.eval()
        self.decoder.eval()

    def reply(self, user_text: str) -> str:
        cleaned = clean_text(user_text)
        if not cleaned:
            return "Sorry, I didn't catch that. Could you rephrase?"

        input_ids = self.vocab.encode(cleaned, self.max_len)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            encoder_outputs, hidden, cell = self.encoder(input_tensor)
            decoder_input = torch.tensor([self.sos_idx], dtype=torch.long, device=self.device)

            output_ids = []
            for _ in range(self.max_len):
                prediction, hidden, cell, _ = self.decoder(decoder_input, hidden, cell, encoder_outputs)
                next_id = prediction.argmax(dim=1).item()
                if next_id == self.eos_idx:
                    break
                output_ids.append(next_id)
                decoder_input = torch.tensor([next_id], dtype=torch.long, device=self.device)

        reply_text = self.vocab.decode(output_ids)
        return reply_text if reply_text else "I'm not trained on that yet, could you try rephrasing?"
