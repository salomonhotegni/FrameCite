# Evaluation protocol

## Current status

Software fixtures are implemented. The real-video benchmark is **not yet measured**.
`evaluation/candidates.json` contains question candidates requiring video review, not gold
answers. Do not describe those candidates or scripted tests as a completed held-out study.

## Annotation and freeze

Use the three lectures in `corpus/manifest.json`. Ingest them, record their local video IDs
and SHA-256 checksums, and review each candidate against the actual media. Replace any
question the selected lectures cannot support. Keep 20 dev and 40 held-out cases, with
eight held-out cases each for spoken explanation, visually dependent facts, temporal
reasoning, cross-video comparison, and absent answers. A visual case requires a fact not
recoverable from its transcript. Temporal cases require at least two observed stages.
Cross-video cases require evidence in at least two videos. Absent questions must be checked
against the whole selected library, not just the initial retrieval results.

Write one JSON object per line to `evaluation/cases.jsonl`:

```json
{"id":"dev-001","split":"dev","category":"spoken","question":"Your verified question","video_ids":["LOCAL_VIDEO_ID"],"required_facts":["A manually verified fact"],"evidence":[{"video_id":"LOCAL_VIDEO_ID","start":100.0,"end":120.0}],"answerable":true,"reviewed":true}
```

Unanswerable cases have empty facts/evidence and `answerable:false`. Keep gold files out of
the corpus index. Use dev cases to settle prompts and retrieval settings. `framecite freeze`
checks review flags/counts and hashes annotations, source code and model configuration.
Never edit held-out settings to improve a disappointing result. A changed system requires
a new evaluation version and fresh test cases for unbiased claims.

## Human rubric

Fill one review row for every system/question, including errors:

- `answer_success`: 1 only if all required facts are correct and no material unsupported
  statement changes the answer; absent cases score 1 only for a correct abstention. Otherwise 0.
- `cited_claims`: number of factual claims carrying citations.
- `supported_claims`: claims for which the cited original interval actually supports the
  statement. Generated descriptions alone do not establish support. Watch each cited clip.
- `required_facts` and `covered_facts`: total gold facts and correctly answered, cited facts.
- `correct_abstention`: 1/0 for absent cases, blank otherwise.
- `retrieval_hit_at_5`: 1 if the first search contains an acceptable gold interval in the
  correct video; use temporal intersection-over-union ≥0.5, or document a reviewed equivalent.
- `notes`: failure explanation, wrong evidence, missed transitions, unreadable writing,
  transcript errors, timeout, provider error, or ambiguous annotation.

Count API errors as answer failures. Report their number separately. Report latency/cost
for successful requests explicitly as such; use the persisted ledger for total billed or
reserved run cost, including failures. Never silently discard failed questions.

Targets: ≥80% on the 32 answerable questions, ≥90% supported cited claims, and at least
7/8 correct abstentions. Subgroup n=8 is descriptive and too small for broad claims.
Report sample counts and failure examples. The three systems share the generation model,
but differ in evidence and workflow; the comparison does not isolate every component.

The ten instruction-injection software fixtures only check that untrusted content cannot
authorize foreign citations. Real model prompt-injection resistance needs separate hosted
runs and human review; passing mechanical tests does not establish it.

