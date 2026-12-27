from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Cue(StrictModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("End must follow start")
        return self


class Segment(Cue):
    id: str
    video_id: str
    visual: str = ""
    frame_times: list[float] = Field(default_factory=list)


class Claim(StrictModel):
    text: str = Field(min_length=1, max_length=2000)
    segment_ids: list[str] = Field(min_length=1, max_length=5)
    quote: str | None = Field(
        default=None,
        max_length=600,
        description="Short verbatim transcript excerpt from a cited segment that supports the "
        "claim. Omit it for claims based on frames.",
    )


class CitedClaim(Claim):
    """A claim after application checks: a quote survives only if found in the transcript."""

    quote_segment_id: str | None = None
    quote_start: float | None = None
    quote_end: float | None = None


class Answer(StrictModel):
    status: Literal["supported", "partial", "insufficient_evidence"]
    claims: list[Claim] = Field(default_factory=list, max_length=12)
    limitations: str = Field(default="", max_length=3000)

    @model_validator(mode="after")
    def consistency(self):
        if self.status == "supported" and not self.claims:
            raise ValueError("Supported answers require claims")
        if self.status == "insufficient_evidence" and self.claims:
            raise ValueError("Insufficient evidence answers cannot contain supported claims")
        if self.status != "supported" and not self.limitations.strip():
            raise ValueError("Explain missing evidence")
        return self


class Source(StrictModel):
    segment_id: str
    video_id: str
    title: str
    start: float
    end: float
    clip_url: str
    frame_urls: list[str]
    frame_times: list[float] = Field(default_factory=list)


class AskRequest(StrictModel):
    question: str = Field(min_length=3, max_length=2000)
    video_ids: list[str] = Field(min_length=1, max_length=20)
    variant: Literal["transcript", "multimodal_rag", "agent"] = "agent"
    previous_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    save: bool = True


class AskResponse(Answer):
    claims: list[CitedClaim] = Field(default_factory=list, max_length=12)
    sources: list[Source]
    trace_id: str
    usage: dict


class LinkRequest(StrictModel):
    url: str = Field(min_length=8, max_length=2048)
    visuals: bool = True


class MomentRequest(StrictModel):
    query: str = Field(min_length=2, max_length=500)
    video_ids: list[str] = Field(default_factory=list, max_length=200)
    limit: int = Field(default=10, ge=1, le=20)


class SearchArgs(StrictModel):
    query: str = Field(min_length=1, max_length=2000)


class InspectArgs(StrictModel):
    segment_id: str = Field(min_length=1, max_length=100)


class FrameCiteError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status
