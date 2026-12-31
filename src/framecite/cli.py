import argparse
import json
import shutil
from pathlib import Path

import httpx

from . import review
from .config import Settings


def main():
    parser = argparse.ArgumentParser(prog="framecite")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start API and demo")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    ingest = commands.add_parser("ingest", help="Ingest a local video or HTTPS link")
    ingest.add_argument("source")
    ingest.add_argument("--subtitles")
    annotate = commands.add_parser(
        "annotate", help="Write a page for checking candidate questions. Makes no paid calls"
    )
    annotate.add_argument("--candidates", default="evaluation/candidates.json")
    annotate.add_argument("--corpus", default="corpus/manifest.json")
    annotate.add_argument("--cases", default="evaluation/cases.jsonl", help="Continue from here")
    annotate.add_argument("--output", default="runtime/annotate.html")
    annotate.add_argument("--api", default="http://127.0.0.1:8000")
    freeze = commands.add_parser(
        "freeze", help="Validate and freeze human-reviewed evaluation cases"
    )
    freeze.add_argument("cases")
    freeze.add_argument("--output", default="evaluation/freeze.json")
    evaluate = commands.add_parser(
        "evaluate", help="Ask every question with each system. Makes paid model calls"
    )
    evaluate.add_argument("cases")
    evaluate.add_argument("--split", choices=["dev", "heldout"], default="heldout")
    evaluate.add_argument(
        "--variants", nargs="+", choices=review.VARIANTS, default=list(review.VARIANTS)
    )
    evaluate.add_argument("--freeze", help="Required for held-out questions")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--api", default="http://127.0.0.1:8000")
    judge = commands.add_parser(
        "judge", help="Score a finished run with an AI model. Makes paid model calls"
    )
    judge.add_argument("folder")
    report = commands.add_parser("report", help="Combine the scored review*.csv files")
    report.add_argument("folder")
    commands.add_parser("doctor", help="Check local prerequisites without paid calls")
    args = parser.parse_args()
    settings = Settings()
    if args.command == "serve":
        import os

        import uvicorn

        os.environ["FRAMECITE_INTERNAL_API"] = f"http://127.0.0.1:{args.port}"
        os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ.setdefault("HF_HOME", str(settings.data_dir.resolve() / "model-cache"))
        os.environ["LANGSMITH_TRACING"] = "false"
        uvicorn.run(
            "framecite.api:app_factory", factory=True, host=args.host, port=args.port, workers=1
        )
    elif args.command == "doctor":
        from .hardware import diagnostics
        from .media import binary

        print(
            json.dumps(
                {
                    "ffmpeg": binary(settings),
                    "api_key_configured": settings.provider_configured(),
                    "provider": settings.provider,
                    "data_dir": str(settings.data_dir.resolve()),
                    "model": settings.model,
                    "answer_model": settings.answer_model,
                    "local_inference": diagnostics(settings),
                },
                indent=2,
            )
        )
    elif args.command == "annotate":
        from .annotate import build

        try:
            build(args.candidates, args.corpus, args.cases, args.output, args.api)
        except httpx.TransportError:
            parser.error(f"FrameCite does not answer at {args.api}. Start it, or pass --api")
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Open {Path(args.output).resolve()} in a browser")
    elif args.command == "judge":
        from . import judge as scorer

        settings.prepare()
        scored, spent = scorer.run(args.folder, settings)
        print(f"Scored {scored} answers for about €{spent:.3f}")
        if any(Path(args.folder).glob("review*.csv")):
            lines = scorer.agreement(args.folder)
            (Path(args.folder) / "agreement.md").write_text("\n".join(lines) + "\n", "utf-8")
            print("\n".join(lines[:12]))
        review.report(args.folder)
    elif args.command in {"freeze", "evaluate", "report"}:
        from . import evaluation

        if args.command == "freeze":
            evaluation.freeze(args.cases, args.output, settings)
        elif args.command == "evaluate":
            evaluation.run(
                args.cases, args.freeze, args.output, args.api, args.split, args.variants
            )
        else:
            review.report(args.folder)
    else:
        from .ingestion import Ingestor
        from .provider import make_provider
        from .retrieval import Retriever
        from .storage import Store, Trace

        store = Store(settings)
        vid = store.create_video(
            Path(args.source).name if not args.source.startswith("https://") else "Linked video"
        )
        folder = settings.data_dir / "videos" / vid
        if args.source.startswith("https://"):
            metadata = {"url": args.source}
        else:
            source = Path(args.source)
            if source.suffix.lower() not in {".mp4", ".mov", ".webm"}:
                raise ValueError("Use MP4, MOV or WebM")
            metadata = {"file": "source" + source.suffix.lower()}
            shutil.copyfile(source, folder / metadata["file"])
        if args.subtitles:
            subs = Path(args.subtitles)
            metadata["subtitles"] = "captions" + subs.suffix.lower()
            shutil.copyfile(subs, folder / metadata["subtitles"])
        (folder / "input.json").write_text(json.dumps(metadata), encoding="utf-8")
        retriever = Retriever(settings, store)
        ingestor = Ingestor(settings, store, retriever, make_provider(settings, store))
        try:
            ingestor.process(vid, Trace(settings, "ingest"))
            print(json.dumps(store.video(vid), indent=2))
        finally:
            ingestor.executor.shutdown()
            retriever.client.close()


if __name__ == "__main__":
    main()
