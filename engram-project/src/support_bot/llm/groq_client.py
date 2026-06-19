"""Groq LLM wrapper with cumulative token + cost accounting."""
from __future__ import annotations

from dataclasses import dataclass, field

from groq import Groq

from support_bot import config
from support_bot.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latencies: list[float] = field(default_factory=list)

    def add(self, prompt: int, completion: int, latency: float = 0.0) -> None:
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += prompt + completion
        if latency:
            self.latencies.append(latency)

    @property
    def cost_usd(self) -> float:
        return (
            self.prompt_tokens / 1_000_000 * config.GROQ_PRICE_INPUT_PER_M
            + self.completion_tokens / 1_000_000 * config.GROQ_PRICE_OUTPUT_PER_M
        )

    @property
    def avg_latency(self) -> float:
        return sum(self.latencies) / len(self.latencies) if self.latencies else 0.0


class GroqLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.client = Groq(api_key=api_key or config.GROQ_API_KEY)
        self.model = model or config.GROQ_MODEL
        self.usage = Usage()

    def complete(self, system: str, user: str, temperature: float = 0.3) -> tuple[str, dict]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
        )
        u = resp.usage
        latency = float(getattr(u, "total_time", 0.0) or 0.0)
        self.usage.add(u.prompt_tokens, u.completion_tokens, latency)
        log.debug("groq %s -> %d prompt + %d completion tok, %.2fs",
                  self.model, u.prompt_tokens, u.completion_tokens, latency)
        text = (resp.choices[0].message.content or "").strip()
        return text, {
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "total_tokens": u.total_tokens,
            "latency_s": round(latency, 3),
        }
