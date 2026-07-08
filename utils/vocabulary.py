class Vocabulary:
    """
    Builds and manages the word2idx / idx2word mappings used to turn
    sentences into integer tensors the model can train on.

    Special tokens (always indices 0-3):
        <PAD>  -> padding, fills sentences out to a fixed length
        <SOS>  -> start of sentence, tells the decoder "begin generating"
        <EOS>  -> end of sentence, tells the decoder "stop generating"
        <UNK>  -> unknown word, used for anything not seen during training
    """

    SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]

    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self.word_count = {}
        for token in self.SPECIAL_TOKENS:
            self._add_word(token)

    def _add_word(self, word: str):
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
            self.word_count[word] = 1
        else:
            self.word_count[word] += 1

    def build_vocab(self, sentences):
        """sentences: list of already-cleaned strings, e.g. ['hi', 'how are you']"""
        for sentence in sentences:
            for word in sentence.split():
                self._add_word(word)

    def encode(self, sentence: str, max_len: int = None):
        """Turn a cleaned sentence into a list of ids, wrapped in <SOS>/<EOS> and padded."""
        tokens = ["<SOS>"] + sentence.split() + ["<EOS>"]
        ids = [self.word2idx.get(w, self.word2idx["<UNK>"]) for w in tokens]
        if max_len is not None:
            if len(ids) < max_len:
                ids = ids + [self.word2idx["<PAD>"]] * (max_len - len(ids))
            else:
                ids = ids[:max_len]
        return ids

    def decode(self, ids):
        """Turn a list of ids back into a readable sentence, dropping special tokens."""
        words = [self.idx2word.get(i, "<UNK>") for i in ids]
        words = [w for w in words if w not in ("<PAD>", "<SOS>", "<EOS>")]
        return " ".join(words)

    def __len__(self):
        return len(self.word2idx)
