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


class FrameChoice(StrictModel):
    # Saying what can be seen comes first, so that the choice of a frame rests on its content.
    visible: str = Field(
        description="What this one frame shows that proves the claim: the words, drawing or object "
        "that can be read or seen in it."
    )
    id: str = Field(description="The ID of that inspected frame, such as F3.")


class Claim(StrictModel):
    # The quote precedes the claim so the model starts from the evidence. It is required in the
    # schema shown to the model, but leaving it out must not cost a paid repair.
    model_config = ConfigDict(
        json_schema_extra=lambda schema: schema.update(
            required=["segment_ids", "quote", "frame", "text"]
        )
    )

    segment_ids: list[str] = Field(min_length=1, max_length=5)
    quote: str | None = Field(
        default=None,
        description="The words spoken in a cited segment that support this claim: one continuous "
        "excerpt of 5 to 25 words copied exactly from its transcript, without ellipses. "
        "Speech only: null for anything written or drawn on a board, slide or screen.",
    )
    frame: FrameChoice | None = Field(
        default=None,
        description="For a claim about something seen: the single inspected frame that shows it "
        "best. Null if the claim rests on a quote.",
    )
    text: str = Field(
        min_length=1, max_length=2000, description="One claim, in your own words, without quoting."
    )


class CitedFrame(StrictModel):
    segment_id: str
    index: int  # Position among the frames inspected in that segment.
    time: float


class CitedClaim(StrictModel):
    """A claim after application checks, labelled with the best evidence that survived them."""

    text: str
    segment_ids: list[str]
    # quote: words found in the transcript. frame: an inspected frame the model pointed to.
    # segment: only an interval is cited, so nothing shows exactly where the support is.
    evidence: Literal["quote", "frame", "segment"]
    quote: str | None = None
    quote_segment_id: str | None = None
    quote_start: float | None = None
    quote_end: float | None = None
    frames: list[CitedFrame] = Field(default_factory=list)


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
    variant: Literal["transcript", "multimodal_rag", "agent"] = "multimodal_rag"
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
