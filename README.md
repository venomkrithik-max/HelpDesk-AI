# HelpDesk AI — Seq2Seq Chatbot with Attention

A help-desk chatbot built with an Encoder–Decoder (LSTM) architecture plus
Bahdanau attention, trained on conversational question/answer pairs.

## Project structure

```
HelpDesk-AI/
├── data/          raw + processed data (vocab.pkl, pairs.pkl)
├── notebooks/     step-by-step scripts/notebooks, one per stage
├── models/        saved encoder.pth / decoder.pth weights
├── app/           Streamlit chat UI
├── utils/         shared code: text_cleaning.py, vocabulary.py
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Week 1 — Data preparation (done ✅)

`notebooks/01_data_preparation.py`:
1. Cleans raw text (lowercase, strip punctuation/emojis/symbols).
2. Builds (question, answer) pairs.
3. Builds a `Vocabulary` (word2idx / idx2word) with `<PAD>`, `<SOS>`,
   `<EOS>`, `<UNK>` special tokens.
4. Encodes sentences to integer ids and pads them to a fixed length.
5. Saves `vocab.pkl` and `pairs.pkl` to `data/` for the next stage.

Run it:
```bash
cd notebooks
python 01_data_preparation.py
```

**To use the real Cornell Movie Dialogs Corpus instead of the sample data:**
1. Download it: https://convokit.cornell.edu/documentation/movie.html
2. Parse `movie_lines.txt` + `movie_conversations.txt` into a list of
   `(question, answer)` string tuples — each line of dialogue paired with
   the line that follows it in the same conversation.
3. Replace the `raw_pairs` list in `01_data_preparation.py` with that list.
   Nothing else needs to change.

## Coming next

- **Week 2:** Encoder (Embedding + LSTM), Decoder (Embedding + LSTM + Linear),
  Bahdanau Attention.
- **Week 3:** Training loop (CrossEntropyLoss, Adam, teacher forcing),
  loss curve plot.
- **Week 4:** Chat inference function + Streamlit UI in `app/`.

## Deliverables checklist

- [x] Data pipeline (`utils/`, `notebooks/01_data_preparation.py`)
- [ ] Trained model (`models/encoder.pth`, `models/decoder.pth`)
- [ ] Streamlit app (`app/app.py`)
- [ ] Loss curve screenshot
- [ ] README (this file)
- [ ] GitHub repository
