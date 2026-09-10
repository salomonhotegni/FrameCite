# Recorded live OpenAI smoke test

Date: 2026-09-10. Model: `gpt-4.1-mini-2025-04-14` via the OpenAI Responses API.

Source: MIT OpenCourseWare, 6.006 Introduction to Algorithms, Spring 2020,
Lecture 2: Data Structures and Dynamic Arrays, Erik Demaine.
[Original lecture](https://www.youtube.com/watch?v=CHhwJjR0mZA&t=300).
The tested excerpt runs from 05:00 to 05:45 in the original. Source material retains
its CC BY-NC-SA terms; no source media is bundled in this repository.

**Question:** What two data-structure approaches does the instructor identify in this excerpt?

**Live answer:** The instructor identifies two data-structure approaches: arrays and
pointer-based (or linked) data structures.

Status: supported. Citation: excerpt 00:00–00:30 (original lecture 05:00–05:30).
The answer matches the supplied transcript. The agent searched the index, inspected
eight timestamped frames plus the transcript, then submitted a typed cited claim.
The generated evidence clip and all eight frame endpoints returned HTTP 200.

| Observation | Value |
|---|---:|
| Question model calls | 3 |
| Question input tokens | 14,907 |
| Question output tokens | 120 |
| Question latency | 16.42 seconds |
| Estimated question cost | EUR 0.008124336 |
| Estimated ingestion + question cost | EUR 0.015290352 |

Costs use the application's configured USD prices, EUR conversion and safety margin,
not a reconciled provider invoice. This single successful case validates the live
integration; it does not establish held-out accuracy or the benefit of visual evidence.
