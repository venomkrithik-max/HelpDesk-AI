"""
Week 1 — Data Preparation
--------------------------
Run this from inside the notebooks/ folder:
    python 01_data_preparation.py

This script currently uses a small hand-written sample so you can see the
pipeline work end-to-end. To switch to the real Cornell Movie Dialogs Corpus:
  1. Download it from https://convokit.cornell.edu/documentation/movie.html
  2. Parse movie_lines.txt + movie_conversations.txt into (question, answer)
     string pairs (one line of dialogue followed by the next line in the
     same conversation).
  3. Replace the `raw_pairs` list below with that parsed list.
Nothing else in this script needs to change.
"""

import os
import pickle
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.text_cleaning import clean_text
from utils.vocabulary import Vocabulary

# ---------------------------------------------------------------------
# Step 1: Raw (question, answer) pairs
# ---------------------------------------------------------------------
raw_pairs = [
    ("Hi", "Hello! How can I help you today?"),
    ("Hello", "Hi there! What can I do for you?"),
    ("Hey", "Hey! How can I help?"),
    ("How are you", "I am fine, thank you for asking."),
    ("What is your name", "I am HelpDesk AI, your virtual support assistant."),
    ("Thank you", "You are welcome!"),
    ("Thanks", "Glad I could help!"),
    ("Bye", "Goodbye! Have a great day."),
    ("Goodbye", "Take care, feel free to come back anytime."),
    ("I forgot my password", "You can reset it from the login page using the forgot password link."),
    ("How do I reset my password", "Click forgot password on the login screen and follow the instructions sent to your email."),
    ("I cannot log into my account", "Please check your username and password, or try resetting your password."),
    ("My account is locked", "Please wait fifteen minutes and try again, or contact support to unlock it."),
    ("My wifi keeps disconnecting", "Try restarting your router and checking your network settings."),
    ("My internet is very slow", "Try restarting your router or moving closer to it."),
    ("I cannot connect to wifi", "Please check that wifi is enabled and you are entering the correct password."),
    ("My laptop battery is draining fast", "Try checking your battery health settings and closing unused apps."),
    ("My laptop is overheating", "Try closing heavy applications and keeping the vents clean."),
    ("My computer is running slow", "Try restarting your computer and closing unused programs."),
    ("My screen is frozen", "Try restarting your computer by holding the power button."),
    ("How do I install this software", "Download the installer from our website and follow the setup instructions."),
    ("The app keeps crashing", "Try updating the app to the latest version or reinstalling it."),
    ("I cannot find the download link", "You can find the download link on our support page."),
    ("How do I update my software", "Go to settings and check for updates, then click install."),
    ("I am not receiving emails", "Please check your spam folder and verify your email settings."),
    ("My email is not syncing", "Try removing and re adding your email account in settings."),
    ("How do I change my email address", "You can update your email address in your account settings."),
    ("I want to cancel my subscription", "You can cancel your subscription from the billing page in your account."),
    ("How do I upgrade my plan", "Go to the billing section and select upgrade plan."),
    ("I was charged twice", "I am sorry about that, please contact billing support for a refund."),
    ("How do I update my payment method", "You can update your payment method in the billing settings."),
    ("My printer is not working", "Try restarting the printer and checking the cable connections."),
    ("The printer is out of paper", "Please add paper to the tray and try printing again."),
    ("How do I connect to vpn", "Open the vpn application and enter your credentials to connect."),
    ("The vpn keeps disconnecting", "Try reconnecting or restarting the vpn application."),
    ("I need help with my order", "Please provide your order number so I can look into it."),
    ("Where is my order", "You can track your order status from the orders page."),
    ("How can I contact support", "You can reach our support team through live chat or email."),
    ("Is there a mobile app", "Yes, our mobile app is available on the app store and play store."),
    ("What are your support hours", "Our support team is available twenty four hours a day, seven days a week."),
]

# ---------------------------------------------------------------------
# Step 2: Clean text
# ---------------------------------------------------------------------
questions = [clean_text(q) for q, _ in raw_pairs]
answers = [clean_text(a) for _, a in raw_pairs]

print("Cleaned pairs:")
for q, a in zip(questions, answers):
    print(f"  Q: {q!r:45} A: {a!r}")

# ---------------------------------------------------------------------
# Step 3 & 4: Build vocabulary (word2idx / idx2word) over both sides
# ---------------------------------------------------------------------
vocab = Vocabulary()
vocab.build_vocab(questions + answers)
print(f"\nVocabulary size (incl. special tokens): {len(vocab)}")
print("Sample mapping:", {k: vocab.word2idx[k] for k in list(vocab.word2idx)[:8]})

# ---------------------------------------------------------------------
# Step 5 & 6: Add <SOS>/<EOS>, encode to ids, pad to a fixed length
# ---------------------------------------------------------------------
longest = max(len(s.split()) for s in questions + answers)
MAX_LEN = longest + 2  # +2 leaves room for <SOS> and <EOS>

encoded_questions = [vocab.encode(q, MAX_LEN) for q in questions]
encoded_answers = [vocab.encode(a, MAX_LEN) for a in answers]

print(f"\nMAX_LEN used for padding: {MAX_LEN}")
print("Example encode  :", questions[0], "->", encoded_questions[0])
print("Example decode  :", vocab.decode(encoded_questions[0]))

# ---------------------------------------------------------------------
# Save artifacts so Week 2 (Encoder/Decoder) can load them directly
# ---------------------------------------------------------------------
data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(data_dir, exist_ok=True)

with open(os.path.join(data_dir, "vocab.pkl"), "wb") as f:
    pickle.dump(vocab, f)

with open(os.path.join(data_dir, "pairs.pkl"), "wb") as f:
    pickle.dump(
        {"questions": encoded_questions, "answers": encoded_answers, "max_len": MAX_LEN},
        f,
    )

print(f"\nSaved vocab.pkl and pairs.pkl to {os.path.abspath(data_dir)}")
