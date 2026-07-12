"""LLM providers behind one interface, including a deterministic mock.

The mock is extractive: it answers with the most relevant sentences from
the retrieved context and cites the chunk they came from. That keeps the
whole pipeline (prompting, citation checking, eval, API) executable and
testable with zero credentials; swap RAGC_LLM=openai for real generation.
"""

from __future__ import annotations

import re

from . import config


class MockLLM:
    name = "mock-extractive"

    def complete(self, system: str, user: str) -> str:
        """Extract the two sentences from the numbered context that share
        the most words with the question, and cite their source blocks."""
        sources = re.findall(
            r"\[(\d+)\]\s*(.+?)(?=\n\[\d+\]|\nQUESTION:)", user, flags=re.S
        )
        question_match = re.search(r"QUESTION:\s*(.+)", user, flags=re.S)
        question_words = set(re.findall(r"[a-z0-9]+", (question_match.group(1) if question_match else "").lower()))

        best: list[tuple[float, str, str]] = []
        for marker, block in sources:
            for sentence in re.split(r"(?<=[.!?])\s+", block.strip()):
                words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                if len(sentence) < 20 or not words:
                    continue
                overlap = len(words & question_words) / (len(words) ** 0.5)
                best.append((overlap, sentence.strip(), marker))
        best.sort(key=lambda item: -item[0])
        if not best:
            return "I cannot answer that from the provided sources."
        picked = best[:2]
        return " ".join(f"{sentence} [{marker}]" for _, sentence, marker in picked)


class OpenAILLM:
    name = "openai"

    def __init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI()

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=config.OPENAI_CHAT_MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""


class OllamaLLM:
    name = "ollama"

    def complete(self, system: str, user: str) -> str:
        import httpx

        resp = httpx.post(
            f"{config.OLLAMA_URL}/api/chat",
            json={
                "model": config.OLLAMA_MODEL,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def get_llm():
    if config.LLM_PROVIDER == "openai":
        return OpenAILLM()
    if config.LLM_PROVIDER == "ollama":
        return OllamaLLM()
    return MockLLM()
