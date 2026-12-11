"""Small text helpers shared by the keyword-based components."""

import re

WORD = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "should", "that",
    "the", "this", "to", "what", "when", "where", "which", "who", "why", "will", "with",
    "you", "your",
})  # fmt: skip


def terms(text: str) -> list[str]:
    """Lower-cased content words of `text`, stopwords removed, in order."""
    return [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]
