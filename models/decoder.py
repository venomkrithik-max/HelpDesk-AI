import torch
import torch.nn as nn

from .attention import BahdanauAttention


class Decoder(nn.Module):
    """
    The "Speaker". Generates the answer ONE WORD AT A TIME.

    On each call (one timestep):
      1. Embed the current input token (either the real previous word during
         teacher forcing, or the model's own last prediction during inference).
      2. Use Attention to build a context vector from the encoder's outputs,
         based on the decoder's current hidden state.
      3. Feed [embedded_word ; context] into the LSTM.
      4. Project the LSTM output to vocabulary size -> a prediction for the next word.

    Shapes:
      input_token     -> (batch,)                  a single token id per batch item
      hidden, cell    -> (num_layers, batch, hidden_size)
      encoder_outputs -> (batch, src_seq_len, hidden_size)

      returns:
      prediction   -> (batch, vocab_size)   raw scores (logits) over the vocabulary
      hidden, cell -> updated LSTM state, feed back in for the next timestep
      attn_weights -> (batch, src_seq_len)  for visualizing what the model focused on
    """

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_idx)
        self.attention = BahdanauAttention(hidden_size)
        self.lstm = nn.LSTM(
            input_size=embed_size + hidden_size,  # word embedding + attention context, concatenated
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_token, hidden, cell, encoder_outputs):
        embedded = self.embedding(input_token).unsqueeze(1)        # (batch, 1, embed_size)

        # attention uses the LAST LSTM layer's hidden state
        context, attn_weights = self.attention(hidden[-1], encoder_outputs)
        context = context.unsqueeze(1)                              # (batch, 1, hidden_size)

        lstm_input = torch.cat([embedded, context], dim=2)          # (batch, 1, embed+hidden)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))

        prediction = self.fc_out(output.squeeze(1))                 # (batch, vocab_size)
        return prediction, hidden, cell, attn_weights
