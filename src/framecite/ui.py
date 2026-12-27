import html
import os

import gradio as gr
import httpx

from .ui_theme import EMPTY_ANSWER, HERO


def library_update(rows, previous, selected):
    """Track observed transitions per browser session, without announcing old videos."""
    current = {v["id"]: v["state"] for v in rows}
    choices = [(v["title"], v["id"]) for v in rows if v["state"] == "ready"]
    ready_ids = {vid for _, vid in choices}
    selected = [vid for vid in (selected or []) if vid in ready_ids]
    notifications = []
    for video in rows:
        old = (previous or {}).get(video["id"])
        if old is None or old == video["state"]:
            continue
        if video["state"] == "ready":
            notifications.append(
                (
                    "ready",
                    f"Processing complete: {video['title']}. "
                    "Open the Ask tab, select your video, enter any question about it, "
                    "then click Find evidence.",
                )
            )
        elif video["state"] == "failed":
            notifications.append(
                (
                    "failed",
                    f"Processing failed: {video['title']}. "
                    "Check the error in the library, then use Retry ingestion.",
                )
            )
    table = [
        [v["title"], v["state"], f"{v['progress']:.0%}", v["error"] or "", v["id"]] for v in rows
    ]
    return choices, selected, table, current, notifications


def build_ui():
    base = os.getenv("FRAMECITE_INTERNAL_API", "http://127.0.0.1:8000")

    def api(method, path, **kwargs):
        with httpx.Client(timeout=125, trust_env=False) as client:
            response = client.request(method, base + path, **kwargs)
            if response.is_error:
                try:
                    message = response.json().get("error", {}).get("message", response.text[:200])
                except ValueError:
                    message = "API request failed"
                raise gr.Error(message)
            return response.json()

    def refresh(previous, selected):
        rows = api("GET", "/videos")
        choices, selected, table, current, notifications = library_update(rows, previous, selected)
        for kind, message in notifications:
            if kind == "ready":
                gr.Info(html.escape(message), title="Video ready", duration=15)
            else:
                gr.Warning(html.escape(message), title="Processing failed", duration=15)
        return (
            gr.CheckboxGroup(choices=choices, value=selected),
            table,
            current,
            "\n".join(message for _, message in notifications) if notifications else gr.skip(),
        )

    def submitted(result, previous, label):
        message = (
            f"{label}. Click Refresh library to see processing progress. "
            "We also check automatically and notify you when your video is ready."
        )
        gr.Info(message, title="Successfully added", duration=12)
        return message, {**(previous or {}), result["id"]: "queued"}

    def upload(path, caption, previous):
        if not path:
            raise gr.Error("Choose a video file")
        with open(path, "rb") as video:
            files = {"file": (os.path.basename(path), video)}
            if caption:
                with open(caption, "rb") as subs:
                    files["subtitles"] = (os.path.basename(caption), subs)
                    result = api("POST", "/videos/upload", files=files)
            else:
                result = api("POST", "/videos/upload", files=files)
        return submitted(
            result, previous, "Video and subtitles uploaded" if caption else "Video uploaded"
        )

    def link(url, previous):
        result = api("POST", "/videos/link", json={"url": url})
        return submitted(result, previous, "Video link added")

    def retry(vid, previous):
        return submitted(api("POST", f"/videos/{vid}/retry"), previous, "Video queued for retry")

    def video_selected(path):
        if path:
            gr.Info(
                "Video selected. Add optional subtitles if needed, then click Upload video.",
                title="Next step",
                duration=10,
            )

    def subtitles_selected(path):
        if path:
            gr.Info(
                "Subtitles attached. Click Upload video to submit them with your selected video.",
                title="Next step",
                duration=10,
            )

    def ask(question, ids, variant):
        if not ids:
            raise gr.Error("Select at least one ready video")
        result = api(
            "POST", "/ask", json={"question": question, "video_ids": ids, "variant": variant}
        )
        parts = [f"<h3>{html.escape(result['status'].replace('_', ' ').title())}</h3>"]
        for claim in result["claims"]:
            parts.append(
                "<p>"
                + html.escape(claim["text"])
                + (" (no exact quote or frame) " if claim["evidence"] == "segment" else " ")
                + " ".join(
                    f'<a href="#evidence-{html.escape(sid)}">[{i + 1}]</a>'
                    for i, sid in enumerate(claim["segment_ids"])
                )
                + "</p>"
            )
        if result["limitations"]:
            parts.append("<p>" + html.escape(result["limitations"]) + "</p>")
        for source in result["sources"]:
            parts.append(
                f'<section id="evidence-{html.escape(source["segment_id"])}">'
                f"<h4>{html.escape(source['title'])} · {source['start']:.1f}–{source['end']:.1f}s</h4>"
                f'<video controls preload="none" width="640" src="{source["clip_url"]}"></video>'
                + "".join(
                    f'<img width="160" alt="Inspected frame" src="{url}">'
                    for url in source["frame_urls"]
                )
                + "</section>"
            )
        trace = api("GET", "/traces/" + result["trace_id"])
        return "\n".join(parts), trace, result["usage"]

    with gr.Blocks(title="FrameCite") as demo:
        observed = gr.State(None)
        poll = gr.Timer(5)
        library_events = {"concurrency_id": "library_updates", "concurrency_limit": 1}
        gr.HTML(HERO)
        with gr.Tabs(elem_id="fc-tabs"):
            with gr.Tab("Library"):
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="fc-card", min_width=280):
                        gr.Markdown(
                            "### Upload a video\nBring a lecture, demo, or talk from your device."
                        )
                        file = gr.File(
                            label="Video · MP4, MOV, WebM",
                            file_types=[".mp4", ".mov", ".webm"],
                            elem_id="fc-upload",
                        )
                        gr.Markdown("Up to **500 MB** · **1 hour** per video")
                        captions = gr.File(
                            label="Optional English subtitles · SRT or VTT",
                            file_types=[".srt", ".vtt"],
                        )
                        upload_btn = gr.Button("Upload video", variant="primary")
                    with gr.Column(elem_classes="fc-card", min_width=280):
                        gr.Markdown(
                            "### Add a video link\nFound something worth understanding? Start here."
                        )
                        url = gr.Textbox(
                            label="YouTube or direct HTTPS video link",
                            placeholder="https://www.youtube.com/watch?v=…",
                        )
                        link_btn = gr.Button("Add video link", variant="primary")
                        gr.Markdown(
                            "**What happens next?**\n\n"
                            "FrameCite prepares the transcript and visual evidence for search. "
                            "Keep this page open: a notification will let you know when your video "
                            "is ready. Then head to **Ask**."
                        )
                status = gr.Textbox(
                    label="Processing updates",
                    interactive=False,
                    elem_id="fc-status",
                    placeholder="Add your first video to get started. Processing updates appear here.",
                )
                gr.Markdown(
                    "### Your library\nProgress updates automatically every 5 seconds.",
                    elem_id="fc-library-heading",
                )
                table = gr.Dataframe(
                    headers=["Title", "State", "Progress", "Error", "ID"],
                    interactive=False,
                    elem_id="fc-library-table",
                )
                with gr.Row(elem_id="fc-library-actions"):
                    refresh_btn = gr.Button("Refresh library", scale=1)
                    cleanup_btn = gr.Button("Clean up library", scale=0, elem_id="fc-cleanup")
                with gr.Accordion("Troubleshoot a failed video", open=False):
                    gr.Markdown("Copy its ID from the library, check the error, then retry.")
                    with gr.Row():
                        retry_id = gr.Textbox(label="Failed video ID", scale=3)
                        retry_btn = gr.Button("Retry ingestion", scale=1)
                with gr.Column(visible=False, elem_id="fc-confirm") as cleanup_confirmation:
                    gr.Markdown(
                        "**Delete all videos from the library?** This permanently removes their "
                        "transcripts, frames, clips and search entries. Spending history is retained."
                    )
                    with gr.Row():
                        confirm_cleanup = gr.Button("Delete all videos", variant="stop")
                        cancel_cleanup = gr.Button("Cancel")
            with gr.Tab("Ask"):
                with gr.Row():
                    with gr.Column(scale=4, min_width=280, elem_classes="fc-card"):
                        gr.Markdown(
                            "### What do you want to know?\nChoose your sources and follow your curiosity."
                        )
                        selection = gr.CheckboxGroup(
                            label="Ready videos",
                            info="Videos appear here when processing is complete.",
                        )
                        question = gr.Textbox(
                            label="Your question",
                            lines=4,
                            elem_id="fc-question",
                            placeholder="Explain the diagram and show the supporting moment.",
                        )
                        gr.Examples(
                            examples=[
                                "Summarize the video",
                                "What are the key takeaways?",
                                "Explain the main diagram and show the evidence.",
                            ],
                            inputs=question,
                            label="Try a question",
                        )
                        ask_btn = gr.Button("Find evidence", variant="primary")
                        with gr.Accordion("Answer settings", open=False):
                            variant = gr.Radio(
                                [
                                    ("Transcript + visual descriptions", "multimodal_rag"),
                                    ("Transcript baseline", "transcript"),
                                    ("Video agent", "agent"),
                                ],
                                value="multimodal_rag",
                                label="System",
                            )
                    with gr.Column(scale=6, min_width=280, elem_classes="fc-card"):
                        gr.Markdown("### Answer & evidence\nExplore the moments behind each claim.")
                        answer = gr.HTML(EMPTY_ANSWER, elem_id="fc-answer")
                        with gr.Accordion("Request details", open=False):
                            usage = gr.JSON(label="Latency and estimated cost")
                            trace = gr.JSON(label="Execution trace")
        gr.HTML('<div class="fc-footer">FrameCite · Ask your videos. Check the evidence.</div>')
        file.upload(video_selected, file)
        captions.upload(subtitles_selected, captions)
        upload_btn.click(upload, [file, captions, observed], [status, observed], **library_events)
        link_btn.click(link, [url, observed], [status, observed], **library_events)
        refresh_inputs = [observed, selection]
        refresh_outputs = [selection, table, observed, status]
        refresh_btn.click(refresh, refresh_inputs, refresh_outputs, **library_events)
        poll.tick(
            refresh, refresh_inputs, refresh_outputs, show_progress="hidden", **library_events
        )
        retry_btn.click(retry, [retry_id, observed], [status, observed], **library_events)
        ask_btn.click(ask, [question, selection, variant], [answer, trace, usage])
        cleanup_btn.click(lambda: gr.Column(visible=True), outputs=cleanup_confirmation)
        cancel_cleanup.click(lambda: gr.Column(visible=False), outputs=cleanup_confirmation)

        def cleanup():
            result = api("DELETE", "/videos?confirm=true")
            choices, rows, current, _ = refresh(None, [])
            return (
                f"Deleted {result['deleted_videos']} videos. Library cleared.",
                choices,
                rows,
                EMPTY_ANSWER,
                None,
                None,
                gr.Column(visible=False),
                None,
                None,
                "",
                "",
                current,
            )

        confirm_cleanup.click(
            cleanup,
            outputs=[
                status,
                selection,
                table,
                answer,
                trace,
                usage,
                cleanup_confirmation,
                file,
                captions,
                url,
                retry_id,
                observed,
            ],
            **library_events,
        )
        demo.load(refresh, refresh_inputs, refresh_outputs, **library_events)
    demo.queue()
    return demo
