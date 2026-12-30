"""Run from the repository root with python -m sage_eval."""

import argparse
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sys

from . import api, augment, retrieval
from .metrics import DOMAINS, evaluate, predictions, questions


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return n


def parser():
    cli = argparse.ArgumentParser(prog="python -m sage_eval")
    sub = cli.add_subparsers(dest="cmd", required=True)
    score = sub.add_parser("score", help="Score final paper titles from JSONL")
    audit = sub.add_parser("coverage", help="Measure title coverage from local chunk catalogs")
    run = sub.add_parser("run", help="Run an API model and score its final selections")
    export = sub.add_parser("queries", help="Export a label-free question JSONL")
    dl = sub.add_parser("download", help="Fetch a subset of the unified Hugging Face dataset")
    search = sub.add_parser("search", help="Test one local retrieval query")
    aug = sub.add_parser("augment", help="Build the final augmented corpus text")
    enc = sub.add_parser("encode", help="Encode augmented text in chunk order")
    doctor = sub.add_parser("doctor", help="Send a small model readiness probe")
    for p in (run, export, score, audit):
        p.add_argument("--task", choices=("short", "open", "all"), default="all")
        p.add_argument("--limit", type=positive, help="First N per task per domain")
    for p in (export, score, audit):
        p.add_argument("--domain", choices=(*DOMAINS, "all"), default="all")
    for p in (run, dl, search, aug):
        p.add_argument("--domain", choices=DOMAINS, required=True)
    for p in (run, dl, search, aug, enc, audit):
        p.add_argument("--assets", default="assets", help="Root of a local SAGE data snapshot")
    for p in (run, search, dl):
        choices = list(retrieval.RETRIEVERS)
        if p == run:
            choices += ["remote", "web"]
        if p == dl:
            choices += ["corpus", "catalog", "chunks", "adapter", "all"]
        p.add_argument("--retriever", choices=choices, default="bm25")
        p.add_argument("--variant", choices=["raw", "augmented"])
    for p in (run, search, enc):
        p.add_argument("--device", help="Torch device for dense encoders")
    for p in (run, search):
        p.add_argument("--matrix", help="New dense embeddings in shared chunk order")
        p.add_argument("--top-k", type=positive, default=5)
    for p in (run, doctor):
        p.add_argument(
            "--rewrite", action="store_true", help="Use a separate REWRITE_* chat endpoint"
        )
    for p in (run, export, aug, enc):
        p.add_argument("--output", required=True, type=Path)
    dl.add_argument(
        "--corpus", action="store_true", help="Also download the domain's Markdown and metadata"
    )
    dl.add_argument("--revision", default="main")
    dl.add_argument("--dry-run", action="store_true")
    search.add_argument("query")
    run.add_argument(
        "--rounds", type=positive, default=1, help="Maximum corpus searches per question"
    )
    run.add_argument("--resume", action="store_true", help="Continue with the same model and split")
    score.add_argument("predictions", type=Path)
    score.add_argument("--allow-missing", action="store_true")
    aug.add_argument("--resume", action="store_true")
    aug.add_argument("--workers", type=positive, default=1)
    aug.add_argument(
        "--terms", help="Reuse extracted terms by doc_id and chunk_idx instead of TERM_*"
    )
    aug.add_argument("--limit", type=positive, help="Maximum number of chunk rows")
    enc.add_argument("--input", required=True)
    enc.add_argument("--retriever", choices=("qwen3", "reasonir", "qwen3-lora"), required=True)
    enc.add_argument("--batch-size", type=positive, default=8)
    return cli


def show(row):
    print(json.dumps(row, ensure_ascii=False, indent=2))


def local(args):
    return retrieval.Retriever(
        args.assets, args.domain, args.retriever, args.variant, args.device, matrix=args.matrix
    )


def run(args, rows):
    import os

    model = api.Client()
    rewriter = api.Client("REWRITE") if args.rewrite else None
    web = args.retriever == "web"
    if web and (args.rounds != 1 or args.top_k != 5):
        raise ValueError(
            "Native web search controls its own search budget. Omit --rounds and --top-k."
        )
    config = dict(
        model=model.name,
        retriever=args.retriever,
        variant=args.variant,
        rounds=None if web else args.rounds,
        top_k=None if web else args.top_k,
        rewriter=rewriter.name if rewriter else None,
        matrix=Path(args.matrix).name if args.matrix else None,
    )
    if args.retriever in retrieval.RETRIEVERS:
        index = Path(args.assets) / retrieval.catalog_path(args.domain)
        config["chunk_index_sha256"] = retrieval.file_sha256(index)
    done = {}
    if args.output.exists():
        if not args.resume:
            raise FileExistsError("Use a new output path or --resume")
        done = predictions(args.output)
        evaluate(rows, done, allow_missing=True)
        with args.output.open(encoding="utf8") as f:
            for line in f:
                if line.strip() and json.loads(line).get("config") != config:
                    raise ValueError("Prediction configuration changed. Choose a new output file.")
    if len(done) == len(rows):
        return show(evaluate(rows, done))
    if args.retriever == "remote":
        search_url = os.getenv("SEARCH_URL")
        if not search_url:
            raise ValueError("Set SEARCH_URL to your retrieval endpoint")
        searcher = nullcontext(api.RemoteSearch(search_url, args.domain))
    elif web:
        searcher = nullcontext(None)
    else:
        searcher = closing(local(args))
    with searcher as engine, args.output.open("a" if args.resume else "x", encoding="utf8") as out:
        for q in rows:
            if q.id in done:
                continue
            row = api.run_one(q, model, engine, rewriter, args.rounds, args.top_k, web)
            row["config"] = config
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            done[q.id] = row["selected_titles"]
            print(f"{len(done)}/{len(rows)} {q.id}", file=sys.stderr)
    show(evaluate(rows, done))


def main():
    args = parser().parse_args()
    if getattr(args, "output", None):
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if getattr(args, "variant", None) and args.retriever not in retrieval.RETRIEVERS:
        raise ValueError("--variant applies to a specific local index")
    if getattr(args, "matrix", None) and args.retriever not in retrieval.RETRIEVERS:
        raise ValueError("--matrix applies to a dense index")
    if args.cmd == "doctor":
        model = api.Client()
        reply = model.chat("Reply with OK.", "Connection check")
        if not reply:
            raise ValueError("Empty model response")
        show({"model": model.name, "chat": "OK"})
        if args.rewrite:
            rewriter = api.Client("REWRITE")
            show(
                {
                    "rewriter": rewriter.name,
                    "example": api.rewrite(rewriter, "scientific retrieval"),
                }
            )
    elif args.cmd == "download":
        retrieval.download(args)
    elif args.cmd == "search":
        with closing(local(args)) as engine:
            show(engine.search(args.query, args.top_k))
    elif args.cmd == "augment":
        augment.build(args)
    elif args.cmd == "encode":
        augment.encode(args)
    else:
        rows = questions(args.task, args.domain, args.limit)
        if args.cmd == "queries":
            with args.output.open("x", encoding="utf8") as f:
                for q in rows:
                    print(json.dumps({"id": q.id, "question": q.text}, ensure_ascii=False), file=f)
        elif args.cmd == "coverage":
            show(retrieval.coverage(args.assets, rows))
        elif args.cmd == "score":
            show(evaluate(rows, predictions(args.predictions), args.allow_missing))
        else:
            run(args, rows)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as e:
        sys.exit(f"SAGE: {e}")
