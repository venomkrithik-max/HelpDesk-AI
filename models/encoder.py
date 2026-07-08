import torch.nn as nn


class Encoder(nn.Module):
    """
    The "Listener". Reads the input question word-by-word and produces:
      - outputs: a hidden state for EVERY timestep (needed by Attention later)
      - hidden, cell: the final LSTM state (a summary of the whole sentence)

    Shapes (batch_first=True throughout this project):
      input_seq -> (batch, seq_len)
      outputs   -> (batch, seq_len, hidden_size)
      hidden    -> (num_layers, batch, hidden_size)
      cell      -> (num_layers, batch, hidden_size)
    """

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, input_seq):
        embedded = self.embedding(input_seq)            # (batch, seq_len, embed_size)
        outputs, (hidden, cell) = self.lstm(embedded)    # outputs: (batch, seq_len, hidden_size)
        return outputs, hidden, cell
