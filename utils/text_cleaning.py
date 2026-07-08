import re


def clean_text(text: str) -> str:
    """
    Lowercase a sentence and strip punctuation, emojis, and symbols.

    Example:
        "Hello!!!"  ->  "hello"
        "My laptop battery is draining FAST 😩" -> "my laptop battery is draining fast"
    """
    text = text.lower()
    # keep only letters, digits, and spaces
    text = re.sub(r"[^a-z0-9\s]", "", text)
    # collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()
    return text


if __name__ == "__main__":
    samples = ["Hello!!!", "How ARE you??", "My laptop battery is draining fast 😩🔋"]
    for s in samples:
        print(f"{s!r:45} -> {clean_text(s)!r}")
