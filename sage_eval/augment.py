"""Build only the final SAGE corpus representation, in the published chunk order."""

from itertools import groupby, islice
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re

from .api import Client, ContextLimit
from .retrieval import raw_chunks, Encoder

EXTRACT = (
    "Read the following text from a scientific paper. The text is divided into chunks. "
    "Focus on the CENTER CHUNK and extract all technical terms, method names, model names, "
    "dataset names, benchmarks, and metrics mentioned. "
    "Output ONLY a comma-separated list, nothing else.\n"
    "If no technical terms are found, output 'None'.\n\n"
    "{text}"
)


def context(chunks, i):
    parts = []
    if i:
        parts.append("[PREVIOUS CHUNK]\n" + chunks[i - 1]["raw_text"])
    parts.append("[CENTER CHUNK]\n" + chunks[i]["raw_text"])
    if i + 1 < len(chunks):
        parts.append("[NEXT CHUNK]\n" + chunks[i + 1]["raw_text"])
    return "\n\n".join(parts)


def extract(client, chunks, i):
    for text in (context(chunks, i), "[CENTER CHUNK]\n" + chunks[i]["raw_text"]):
        try:
            return client.chat(
                "", EXTRACT.format(text=text), temperature=0.3, top_p=0.8, max_tokens=256
            ).strip()
        except ContextLimit:
            continue
    return ""


def render(chunks, i, metadata, terms):
    """Same field order, boundary sentences, and two term lines as the final run."""
    c = chunks[i]
    lines = [f'paper_title: "{c["paper_title"]}"']
    authors = metadata.get("authors")
    if authors:
        lines.append("authors: " + ", ".join(authors))
    for key in ("year", "venue"):
        if metadata.get(key):
            lines.append(f"{key}: {metadata[key]}")
    for pos, label, ix in ((i - 1, "Previous", -1), (i + 1, "Next", 0)):
        if 0 <= pos < len(chunks):
            sentence = re.split(r"(?<=[.!?])\s+", chunks[pos]["raw_text"].strip())[ix]
            if sentence:
                lines.append(f"{label} context: {sentence}")
    if terms:
        lines.extend([f"Key terms: {terms}"] * 2)
    return "\n".join(lines) + "\n\n" + c["raw_text"]


def build(args):
    root = Path(args.assets)
    meta_path = root / "metadata" / (args.domain + "_mapping.json")
    meta = {r["doc_id"]: r for r in json.loads(meta_path.read_text(encoding="utf8"))}
    folder = root / "chunk_meta" / args.domain
    source = raw_chunks(
        folder / "chunk256_merged_index.json", folder / "chunk256_merged_texts.json"
    )
    terms = json.loads(Path(args.terms).read_text(encoding="utf8")) if args.terms else None
    client = Client("TERM") if terms is None else None

    def inputs():
        for doc, group in groupby(source, lambda c: c["doc_id"]):
            paper = list(group)
            for i, c in enumerate(paper):
                if args.limit and c["row_idx"] >= args.limit:
                    return
                yield paper, i

    def process(pair):
        paper, i = pair
        c = paper[i]
        doc, key = c["doc_id"], str(c["chunk_idx"])
        if terms is None:
            keywords = extract(client, paper, i)
        else:
            keywords = terms.get(doc, {}).get(key, {}).get("terms", "")
        row = {k: c[k] for k in ("row_idx", "doc_id", "chunk_idx")}
        row.update(terms=keywords, text_for_embedding=render(paper, i, meta[doc], keywords))
        return row

    remaining = inputs()
    if args.resume and args.output.is_file():
        with args.output.open(encoding="utf8") as prev:
            for line in prev:
                item = next(remaining, None)
                if item is None or not line.endswith("\n"):
                    raise ValueError("Partial line or incompatible resume range")
                paper, i = item
                saved = json.loads(line)
                if any(saved[k] != paper[i][k] for k in ("doc_id", "row_idx", "chunk_idx")):
                    raise ValueError("Resume file belongs to a different chunk table")
    mode = "a" if args.resume else "x"
    with args.output.open(mode, encoding="utf8") as out, ThreadPoolExecutor(args.workers) as pool:
        while batch := list(islice(remaining, 4 * args.workers)):
            for row in pool.map(process, batch):
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)


def encode(args):
    """Batch the final texts into a new matrix, preserving row IDs."""
    import numpy as np

    path = Path(args.input)
    with path.open("rb") as f:
        n = sum(1 for _ in f)
    if not n or Path(args.output).exists():
        raise ValueError("Use a nonempty JSONL input and a fresh output path")
    encoder = Encoder(args.retriever, Path(args.assets) / "retriever/qwen3-lora", args.device)
    temp = args.output.with_suffix(args.output.suffix + ".partial")
    matrix = np.lib.format.open_memmap(temp, mode="w+", dtype="float32", shape=(n, 4096))
    with path.open(encoding="utf8") as f:
        for start in range(0, n, args.batch_size):
            group = [json.loads(s) for s in islice(f, args.batch_size)]
            if any(r["row_idx"] != start + i for i, r in enumerate(group)):
                raise ValueError("Expected contiguous chunk rows starting at 0")
            matrix[start : start + len(group)] = encoder.encode(
                [r["text_for_embedding"] for r in group]
            )
    matrix.flush()
    del matrix
    temp.replace(args.output)
