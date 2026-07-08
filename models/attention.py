import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    """
    At each decoding step, looks back over every encoder timestep and decides
    how much to "pay attention to" each input word, given what the decoder
    currently knows (its hidden state).

    Inputs:
      decoder_hidden  -> (batch, hidden_size)            current decoder hidden state (last layer)
      encoder_outputs -> (batch, seq_len, hidden_size)    every encoder timestep's output

    Returns:
      context       -> (batch, hidden_size)       weighted sum of encoder_outputs
      attn_weights  -> (batch, seq_len)            how much weight each input word got (sums to 1)
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.W_encoder = nn.Linear(hidden_size, hidden_size)
        self.W_decoder = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)

    def forward(self, decoder_hidden, encoder_outputs):
        decoder_hidden_expanded = decoder_hidden.unsqueeze(1)  # (batch, 1, hidden_size)

        # additive ("Bahdanau") score: V * tanh(W1*encoder + W2*decoder)
        score = self.V(
            torch.tanh(self.W_encoder(encoder_outputs) + self.W_decoder(decoder_hidden_expanded))
        )  # (batch, seq_len, 1)

        attn_weights = torch.softmax(score, dim=1)               # (batch, seq_len, 1)
        context = torch.sum(attn_weights * encoder_outputs, dim=1)  # (batch, hidden_size)

        return context, attn_weights.squeeze(-1)  # context, (batch, seq_len)
