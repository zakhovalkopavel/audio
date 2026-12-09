from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Segment:
    index: int
    start: float
    end: float
    text: str
    language: str
    language_probability: float
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    temperature: float
    translations: dict[str, str] = field(default_factory=dict)

    def stats_dict(self) -> dict:
        return asdict(self)
