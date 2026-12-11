"""A no-LLM fallback: quotes the sentences that best match the question, with citations.

It lets the app (and a public demo) run with zero API keys and zero cost.
"""

import re

from app.llm.base import ChatMessage
from app.textutil import terms

_SOURCE = re.compile(r"<source id=\"(\d+)\"[^>]*>\n(.*?)\n</source>", re.S)
_QUESTION = re.compile(r"Question: (.*)\Z", re.S)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _terms(text: str) -> set[str]:
    return {w for w in terms(text) if len(w) > 1}


class ExtractiveProvider:
    name = "extractive"

    def complete(self, system: str, messages: list[ChatMessage]) -> str:
        content = messages[-1]["content"]
        sources = _SOURCE.findall(content)
        match = _QUESTION.search(content)
        q_terms = _terms(match.group(1)) if match else set()

        quotes: list[tuple[int, str, str]] = []  # (overlap, sentence, source id)
        for sid, text in sources:
            sentences = [" ".join(s.split()) for s in _SENTENCE.split(text) if s.strip()]
            for sentence in sentences:
                overlap = len(q_terms & _terms(sentence))
                if overlap:
                    quotes.append((overlap, sentence, sid))

        if not quotes:
            if not sources:
                return "I couldn't find anything about that in the uploaded documents."
            # No keyword overlap: fall back to the opening of the best passage.
            sid, text = sources[0]
            return f"The closest passage I found: {' '.join(text.split())[:300]} [{sid}]"

        quotes.sort(key=lambda q: q[0], reverse=True)
        best = quotes[:3]
        lines = ["From the documents (no LLM configured, quoting directly):", ""]
        lines += [f"- {sentence} [{sid}]" for _, sentence, sid in best]
        return "\n".join(lines)
