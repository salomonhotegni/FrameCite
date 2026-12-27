from conftest import ScriptedProvider, call

from framecite.agent import Agent
from framecite.schema import AskRequest


class RecordingProvider(ScriptedProvider):
    def __init__(self, steps):
        super().__init__(steps)
        self.offered = []
        self.choices = []
        self.prompts = []

    def call(self, messages, system, tools, trace, deadline, **kwargs):
        self.offered.append([t["name"] for t in tools])
        self.choices.append(kwargs.get("tool_choice"))
        self.prompts.append(system)
        return super().call(messages, system, tools, trace, deadline, **kwargs)


def test_summary_finalizes_after_three_inspections(settings, store, retriever, video):
    vid, segment, _ = video
    retriever.index([segment])
    provider = RecordingProvider(
        [call("search_segments", {"query": "summary"})]
        + [call("inspect_segment", {"segment_id": segment.id})] * 3
        + [
            call(
                "submit_answer",
                {
                    "status": "supported",
                    "claims": [{"text": "The video explains arrays.", "segment_ids": [segment.id]}],
                },
            )
        ]
    )
    response = Agent(settings, store, retriever, provider).ask(
        AskRequest(question="Summarize the video", video_ids=[vid], variant="agent")
    )
    assert response.status == "supported"
    assert response.usage["model_calls"] == 5
    assert provider.offered[-1] == ["submit_answer"]
    assert provider.choices[-1] == {"type": "tool", "name": "submit_answer"}
    assert '"inspections_remaining": 0' in provider.prompts[-1]
    assert response.sources[0].segment_id == segment.id


def test_search_disappears_after_two_calls_but_inspection_still_available(
    settings, store, retriever, video
):
    vid, segment, _ = video
    retriever.index([segment])
    provider = RecordingProvider(
        [
            call("search_segments", {"query": "summary"}),
            call("search_segments", {"query": "array"}),
            call("inspect_segment", {"segment_id": segment.id}),
            call(
                "submit_answer",
                {
                    "status": "supported",
                    "claims": [
                        {"text": "The video discusses arrays.", "segment_ids": [segment.id]}
                    ],
                },
            ),
        ]
    )
    Agent(settings, store, retriever, provider).ask(
        AskRequest(question="Summarize the video", video_ids=[vid], variant="agent")
    )
    assert "search_segments" not in provider.offered[2]
    assert "inspect_segment" in provider.offered[2]


def test_final_answer_repair_remains_available_after_inspection_limit(
    settings, store, retriever, video
):
    vid, segment, _ = video
    retriever.index([segment])
    provider = RecordingProvider(
        [call("search_segments", {"query": "summary"})]
        + [call("inspect_segment", {"segment_id": segment.id})] * 3
        + [
            call(
                "submit_answer",
                {
                    "status": "supported",
                    "claims": [{"text": "Bad citation.", "segment_ids": ["unknown"]}],
                },
            ),
            call(
                "submit_answer",
                {
                    "status": "partial",
                    "claims": [{"text": "Arrays are discussed.", "segment_ids": [segment.id]}],
                    "limitations": "This summary covers the inspected evidence only.",
                },
            ),
        ]
    )
    response = Agent(settings, store, retriever, provider).ask(
        AskRequest(question="Summarize the video", video_ids=[vid], variant="agent")
    )
    assert response.status == "partial"
    assert response.usage["model_calls"] == 6
    assert provider.offered[-2:] == [["submit_answer"], ["submit_answer"]]
    import json

    feedback = json.loads(provider.messages[-1][-1]["content"][0]["content"])
    assert feedback["allowed_citation_ids"] == [segment.id]
    assert "not inspected" in feedback["errors"][0]["message"]


def test_schema_validation_error_can_be_traced_and_repaired(settings, store, retriever, video):
    vid, _, _ = video
    provider = RecordingProvider(
        [
            call("submit_answer", {"status": "supported", "claims": []}),
            call(
                "submit_answer",
                {
                    "status": "insufficient_evidence",
                    "claims": [],
                    "limitations": "No evidence was inspected.",
                },
            ),
        ]
    )
    result = Agent(settings, store, retriever, provider).ask(
        AskRequest(question="Summarize the video", video_ids=[vid], variant="agent")
    )
    import json

    events = [
        json.loads(line)
        for line in (settings.data_dir / "traces" / (result.trace_id + ".jsonl"))
        .read_text()
        .splitlines()
    ]
    rejection = next(e for e in events if e["event"] == "output_rejected")
    assert rejection["issues"][0]["type"] == "value_error"
    assert "ctx" not in rejection["issues"][0]
    assert result.status == "insufficient_evidence"
