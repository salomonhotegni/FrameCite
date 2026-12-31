# Evaluation protocol

## Current status

The first held-out study is complete: the questions were answered on 2026-12-28 and scored by
2026-12-30. The default mode answered 5 of 20 correctly and met one of its three targets. See the
[results](VALIDATION.md#held-out-study-2026-12-30). These questions have now been used, so a later
version needs new ones.

`evaluation/candidates.json` contains question candidates requiring video review, not gold answers.

## The study, fixed before any held-out answer exists

- **Size:** 20 held-out questions, four of each type: spoken explanation, visually dependent facts,
  temporal reasoning, cross-video comparison and absent answers. All three systems answer each one,
  so there are 60 answers. The first plan had 40 held-out questions. It was reduced on 2026-12-27,
  after the development check and before any held-out question had been asked, to what one person can
  check and one reviewer can score.
- **Main result:** how many of the 20 the default mode, `multimodal_rag`, answers correctly, with its
  95% interval. At 16 of 20 that is 56% to 94%. Comparisons between systems and question types are
  descriptive.
- **Questions:** an AI assistant chose 16 of the earlier candidates that the lectures appear to cover,
  from their transcripts and boards. It wrote four new absent questions on nearby subjects, because
  the earlier ones were too easy to decline. The author checked all of them against the lectures,
  reworded four visual ones and wrote the facts. Before the questions were frozen and any was asked,
  details that three questions did not ask for were removed at the assistant's suggestion.
- **Scoring:** by someone who has not worked on FrameCite and sees only the reviewer page.
- **Publication:** the result is published whether it is good or bad.

The other candidates are kept under `reserve` for a later version, which needs fresh questions.

## Annotation and freeze

Use the three lectures in `corpus/manifest.json`. Ingest them, record their local video IDs
and SHA-256 checksums, and review each candidate against the actual media. Replace any
question the selected lectures cannot support with another of the same type. Development questions
are optional: check as many as are useful for refining the system. A visual case requires a fact not
recoverable from its transcript. Temporal cases require at least two observed stages.
Cross-video cases require evidence in at least two videos. Absent questions must be checked
against the whole selected library, not just the initial retrieval results.

### The question page

1. Add the three lectures from `corpus/manifest.json` as links. Leave **Describe what's on screen**
   off to add them without model calls. Visual descriptions can be added later under the same video
   IDs, and are needed before the study runs.
2. With FrameCite running, write the page and open the file it names. Pass `--api` if the server is
   not at `http://127.0.0.1:8000`:

   ```sh
   framecite annotate
   ```

3. For each question, write the facts a correct answer must state and mark where they are shown or
   said. The page plays the lectures, searches their transcripts and checks each entry against the
   rules here. It suggests no answers, and nobody should ask FrameCite or another AI for the facts:
   the reference must not come from the kind of system it judges.
4. Download `cases.jsonl` and save it as `evaluation/cases.jsonl`. It contains only the questions
   marked as checked.

A candidate may have a `look` list, such as `"mit-6006-2020-lecture03@15:40"`. The page then offers a
button that plays the lecture from there. It is a place to start watching, not a proposed interval.

For the second study, whose questions are in `evaluation/study-2/candidates.json`, use:

```sh
framecite annotate --candidates evaluation/study-2/candidates.json \
  --cases evaluation/study-2/cases.jsonl --output runtime/annotate-2.html
```

An AI assistant drafted these questions from the transcripts and pictures of the lectures. It did not
use FrameCite's search, descriptions or answers, and it gives no facts.

Unfinished work stays in that browser. To continue elsewhere, or to change checked questions, run
`framecite annotate` again: it starts from `evaluation/cases.jsonl`. Where the two differ, the page
keeps the work in the browser, unless the file holds a version that the browser has never seen. Do not delete and re-add a
lecture after this, because its ID would change.

Keep each interval within 45 seconds. A retrieved section lasts 30 seconds and must cover half of an
interval to count as found, so a longer one could never be found.

The file has one JSON object per line:

```json
{"id":"dev-001","split":"dev","category":"spoken","question":"Your verified question","video_ids":["LOCAL_VIDEO_ID"],"required_facts":["A manually verified fact"],"evidence":[{"video_id":"LOCAL_VIDEO_ID","start":100.0,"end":120.0}],"answerable":true,"reviewed":true}
```

Unanswerable cases have empty facts/evidence and `answerable:false`. Keep gold files out of
the corpus index. Use dev cases to settle prompts and retrieval settings. `framecite freeze`
checks review flags/counts and hashes annotations, source code and model configuration.
Never edit held-out settings to improve a disappointing result. A changed system requires
a new evaluation version and fresh test cases for unbiased claims.

## Running

1. Refine on the development questions. These runs need no freeze, only reviewed cases:

   ```sh
   framecite evaluate evaluation/cases.jsonl --split dev --output runtime/eval/dev-001
   ```

   To measure `FRAMECITE_REVISE_CLAIMS`, run once with it off and once with it on, restarting the
   server in between. Compare answer quality, citation support and unnecessary abstentions. Keep it
   only if support rises without more unnecessary abstentions.
2. Settle the code and settings, then freeze.
3. Run the held-out questions once:

   ```sh
   framecite evaluate evaluation/cases.jsonl --freeze evaluation/freeze.json --output runtime/eval/run-001
   ```

All three systems answer every question, so both commands make paid model calls. The runner refuses
a server whose code differs from the working copy. It stops without recording an answer if the
budget, quota or key fails; the same command then continues where it ended. Other API errors are
recorded and count as failed answers.

## Blind review

A finished run contains:

| File | For |
|---|---|
| `review.html` | Reviewers. Answers from all systems in random order, under numbers |
| `key.json`, `outputs.jsonl` | The study owner only: they say which system wrote each answer |
| `review.json`, `cases.json`, `run.json` | The report |

Send reviewers only `review.html`. It plays the videos from the FrameCite server at the address used
for the run, so open it on that computer, or with that address reachable. Links to YouTube are a
fallback. Reviewers should not have worked on the system.

Blinding is not perfect. The page shows cited moments without saying whether each is a quote or a
frame, but only the agent can cite frames, so a visual claim with an exact moment and no quote is a
hint. Say so when publishing results.

For each answer the reviewer:

1. **Checks the citations, timed.** Each claim is rated `exact` (supported at the moment or words
   cited), `section` (supported only elsewhere in the cited section, or the claim cites no exact
   moment) or `none`. Generated descriptions do not establish support: watch the clip. The reference
   facts stay hidden, so the time reflects the citations alone. The page asks the reviewer to play
   something for every claim before going on, but cannot tell whether they watched it. Pausing, or leaving the tab, stops
   the clock.
2. **Checks the content, not timed.** Marks each required fact as stated correctly or not, whether
   an absent question was clearly declined, and whether anything wrong or unsupported changes what a
   reader would conclude. Notes record the reason: wrong evidence, missed transition, unreadable
   writing, transcript error or ambiguous annotation.

The download is a CSV named after the reviewer, such as `review-1.csv`. Put all of them in the run
folder. Reviewers may divide the answers; if two score the same one, the first file by name counts
and the report gives their agreement and Cohen's kappa. Settle differences together and save the
agreed rows as `review-final.csv`, which takes precedence and is left out of the agreement. If a second
person is available, have at least a quarter of the answers scored twice. With one reviewer, say that
agreement is unknown.

## Automatic scoring

`framecite judge runtime/eval/dev-002` scores a finished run with an AI model, `gpt-5.6-luna`, so that a
change can be measured without a reviewer. It costs about EUR 0.004 per answer and saves `judge.csv`,
in the reviewers' format. The model gets the shuffled answers without the system names, the required
facts, and the transcript and four frames of each cited section. The report says when a model did the
scoring. If the folder also has a person's scores, those count, and `agreement.md` compares the two.

The model was compared with the reviewer of the first held-out study on 2026-12-30. Its instructions
had been adjusted on half of the questions (30 answers), with `gpt-6-luna` as the judge. That model now
writes the default mode's answers, and a model must not grade its own, so `gpt-5.6-luna` replaced it. The
instructions stayed the same:

| Agreement with the reviewer | Half used for the instructions | Other half |
|---|---|---|
| Answer correct or not | 30 of 30 | 26 of 28 |
| Required fact stated or not | 92% | 93% |
| Answer misleading or not | 70% | 71% |
| Claim supported or not | 82% | 76% |

- Use it to compare versions, mainly by facts stated. Its citation support is too generous: in the
  other half it accepted 29 of 33 claims, the reviewer 23.
- The other half held no fully correct answer to an answerable question and only two stated facts, so
  it shows that the model rejects bad answers, not yet that it recognizes good ones.
- A published result needs new questions, says that a model scored it, and has a person check a sample.

## Report

`framecite report runtime/eval/run-001` writes `report.md`, by question type and system:

- **Answer quality**: every required fact is correct and nothing misleading changes the answer; an
  absent question is clearly declined. It includes 95% intervals (Clopper-Pearson).
- **Citation support** and **precision**: claims the cited section supports, and, among claims that
  cite an exact moment, those supported at that moment.
- **Abstentions**: correct on absent questions, unnecessary on answerable ones.
- **Verification time**: median per answer that makes claims.
- **Cost**: mean per completed request, and the agent's extra cost for each additional correct
  answer. For the total billed or reserved, including failures, use the persisted ledger.
- **First search**: one of the sections from the first search covers at least half of a gold interval
  in the correct video. This is computed from the trace, not scored by reviewers. The first study
  searched for five sections; later versions search for twelve. In the default mode this now only
  affects the visual descriptions, because the model reads the full transcripts.
- Paired wins and losses of the agent, API errors, agreement and every failed answer.

Never silently discard failed questions.

Targets: ≥80% on the 16 answerable questions, ≥90% supported cited claims, and at least
3/4 correct abstentions. Subgroup n=4 is descriptive and too small for broad claims.
Report sample counts and failure examples. The three systems differ in evidence and
workflow, and the default mode also in its generation model, so the comparison does not isolate any one
component. In the first study all three used the same model.

The ten instruction-injection software fixtures only check that untrusted content cannot
authorize foreign citations. Real model prompt-injection resistance needs separate hosted
runs and human review; passing mechanical tests does not establish it.

