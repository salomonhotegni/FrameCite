from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAMECITE_", env_file=".env", extra="ignore")
    data_dir: Path = Path("runtime")
    api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias="ANTHROPIC_API_KEY", exclude=True
    )
    openai_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias="OPENAI_API_KEY", exclude=True
    )
    provider: Literal["openai", "anthropic"] = "openai"
    model: str | None = None
    budget_eur: float = Field(default=30, gt=0, le=30)
    eur_per_usd: float = Field(default=1.10, gt=0)
    cost_margin: float = Field(default=1.20, ge=1)
    input_usd_per_million: float | None = Field(default=None, gt=0)
    output_usd_per_million: float | None = Field(default=None, gt=0)
    # Writes the default mode's answers, from the full transcripts of the chosen videos. It is only
    # set by default beside OpenAI's default model: elsewhere, reading that much may cost far more.
    answer_model: str | None = None
    answer_input_usd_per_million: float | None = Field(default=None, gt=0)
    answer_output_usd_per_million: float | None = Field(default=None, gt=0)
    # Longer selections, over about five hours of speech, are searched instead. 0 always searches.
    full_transcript_chars: int = Field(default=400_000, ge=0)
    deadline_seconds: float = Field(default=120, gt=0, le=120)
    max_bytes: int = Field(default=500_000_000, gt=0, le=500_000_000)
    max_duration: float = Field(default=3600, gt=0, le=3600)
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    # Concurrent hosted visual descriptions per video. Affects speed, not results.
    caption_workers: int = Field(default=4, ge=1, le=16)
    # Ask the agent once to fix, narrow or remove claims that lack a verified quote or frame.
    # Costs one more model call. Off until an evaluation shows that it helps.
    revise_claims: bool = False
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    whisper_model: str = "small.en"
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    embedding_device: Literal["cpu", "cuda", "auto"] | None = None
    whisper_device: Literal["cpu", "cuda", "auto"] | None = None
    device_index: int = Field(default=0, ge=0)
    embedding_precision: Literal["float32", "float16"] = "float32"
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    whisper_compute_type: Literal["auto", "int8", "float32", "float16", "int8_float16"] = "auto"

    @model_validator(mode="after")
    def provider_defaults(self):
        defaults = (
            ("gpt-4.1-mini-2025-04-14", 0.4, 1.6)
            if self.provider == "openai"
            else ("claude-haiku-4-5-20251001", 1, 5)
        )
        self.model = self.model or defaults[0]
        if self.model != defaults[0] and (
            self.input_usd_per_million is None or self.output_usd_per_million is None
        ):
            raise ValueError("Custom models require explicit input and output pricing")
        if self.input_usd_per_million is None:
            self.input_usd_per_million = defaults[1]
        if self.output_usd_per_million is None:
            self.output_usd_per_million = defaults[2]
        answers = ("gpt-6-luna", 0.10, 0.50)
        if self.answer_model is None and self.model == "gpt-4.1-mini-2025-04-14":
            self.answer_model = answers[0]
        prices = (self.answer_input_usd_per_million, self.answer_output_usd_per_million)
        if self.answer_model == answers[0]:
            self.answer_input_usd_per_million = prices[0] or answers[1]
            self.answer_output_usd_per_million = prices[1] or answers[2]
        elif self.answer_model and None in prices:
            raise ValueError("Custom answer models require explicit input and output pricing")
        return self

    def for_answers(self):
        """These settings with the answer model as the model."""
        return self.model_copy(
            update={
                "model": self.answer_model,
                "input_usd_per_million": self.answer_input_usd_per_million,
                "output_usd_per_million": self.answer_output_usd_per_million,
            }
        )

    def provider_configured(self):
        key = self.openai_api_key if self.provider == "openai" else self.api_key
        return bool(key.get_secret_value())

    def prepare(self):
        for name in ("videos", "traces", "index"):
            (self.data_dir / name).mkdir(parents=True, exist_ok=True)

    def evaluation_config(self):
        return self.model_dump(
            mode="json",
            exclude={"data_dir", "ffmpeg", "ffprobe", "api_key", "caption_workers"},
        )

    def fingerprint(self):
        import hashlib
        import json

        return hashlib.sha256(
            json.dumps(self.evaluation_config(), sort_keys=True).encode()
        ).hexdigest()
