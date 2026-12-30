"""SAGE retrieval. Each index maps back to the same domain-specific chunk table."""

from array import array
from collections import defaultdict
from contextlib import closing
from itertools import zip_longest
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

DATASET = "HughieHu/SAGE"
QWEN = "Qwen/Qwen3-Embedding-8B"
QWEN_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
REASON = "reasonir/ReasonIR-8B"
RETRIEVERS = ("bm25", "qwen3", "reasonir", "qwen3-lora")
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
REASON_INSTRUCTION = "<|user|>\nGiven a science post, retrieve relevant passages that help answer the post\n<|embed|>\n"


def paths(domain, name, variant=None):
    """Return only the assets needed to search one domain."""
    if name not in RETRIEVERS:
        raise ValueError(f"Unknown retriever: {name}")
    variant = variant or ("augmented" if name == "qwen3-lora" else "raw")
    if variant not in ("raw", "augmented"):
        raise ValueError(f"Unknown corpus variant: {variant}")
    if name == "qwen3-lora" and variant != "augmented":
        raise ValueError("Only the augmented index is available for qwen3-lora")
    prefix = f"chunk_meta/{domain}/chunk256_merged_"
    files = [prefix + "index.json", prefix + "texts.json"]
    if name == "bm25":
        # Keep the original raw path so existing snapshots continue to work.
        folder = "indices/bm25" if variant == "raw" else "indices/bm25/augmented"
        files.append(f"{folder}/{domain}/bm25_chunk256_merged.json")
    else:
        files.append(f"indices/{name}/{variant}/{domain}/chunk256_embeddings.npy")
    if name == "qwen3-lora":
        files.extend(
            [
                f"indices/qwen3-lora/augmented/{domain}/row_to_chunk.npy",
                "retriever/qwen3-lora/adapter_config.json",
                "retriever/qwen3-lora/adapter_model.safetensors",
            ]
        )
    return files


def catalog_path(domain):
    return f"chunk_meta/{domain}/chunk256_merged_index.json"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(args):
    from huggingface_hub import snapshot_download

    patterns = []
    if args.retriever == "all":
        for name in RETRIEVERS:
            for variant in (["augmented"] if name == "qwen3-lora" else ["raw", "augmented"]):
                patterns.extend(paths(args.domain, name, variant))
    elif args.retriever == "adapter":
        patterns.extend(
            [
                "retriever/qwen3-lora/adapter_config.json",
                "retriever/qwen3-lora/adapter_model.safetensors",
            ]
        )
    elif args.retriever == "catalog":
        patterns.append(catalog_path(args.domain))
    elif args.retriever == "chunks":
        patterns.extend(
            [f"chunk_meta/{args.domain}/*.json", f"metadata/{args.domain}_mapping.json"]
        )
    elif args.retriever != "corpus":
        patterns.extend(paths(args.domain, args.retriever, args.variant))
    if args.corpus or args.retriever == "corpus":
        patterns.extend([f"corpus/{args.domain}/*.json", f"metadata/{args.domain}_mapping.json"])
    # Older releases use a single matrix. Their snapshots lack these optional files.
    optional = set()
    for path in patterns:
        if path.endswith("/chunk256_embeddings.npy"):
            optional.add(path.replace("embeddings.npy", "embeddings_part2.npy"))
            optional.add("indices/dense_manifest.json")
    requested = sorted(set(patterns) | optional)
    print("Requesting from", DATASET, *requested, sep="\n")
    if not args.dry_run:
        snapshot_download(
            DATASET,
            repo_type="dataset",
            local_dir=args.assets,
            allow_patterns=requested,
            revision=args.revision,
        )
        for pattern in patterns:
            if not any(Path(args.assets).glob(pattern)):
                raise FileNotFoundError(f"No files matched {pattern}")


def _items(file, prefix):
    import ijson

    with file.open("rb") as f:
        yield from ijson.items(f, prefix, use_float=True)


def coverage(root, questions):
    """Measure title availability independently of any model or retrieval run."""
    from .metrics import evaluate, normalize

    available = {}
    for domain in sorted({q.domain for q in questions}):
        index = Path(root) / catalog_path(domain)
        titles = set()
        for i, row in enumerate(_items(index, "item")):
            if row["row_idx"] != i:
                raise ValueError(f"Noncontiguous catalog at {domain} row {i}")
            title = row.get("paper_title")
            if title and title.strip():
                titles.add(normalize(title))
        if not titles:
            raise ValueError(f"No titles in {index}")
        available[domain] = titles
    matches = {q.id: [t for t in q.weights if t in available[q.domain]] for q in questions}
    result = {}
    for task, report in evaluate(questions, matches).items():
        items = [q for q in questions if q.task == task]
        full = sum(len(matches[q.id]) == len(q.weights) for q in items)
        empty = sum(not matches[q.id] for q in items)
        result[task] = {
            "questions": len(items),
            "all_titles": full,
            "some_titles": len(items) - full - empty,
            "no_titles": empty,
            "macro_coverage_percent": report["macro_percent"],
        }
    return {"catalog_title_coverage": result}


def raw_chunks(index, texts):
    """Stream aligned chunks for retrieval or offline augmentation."""
    for i, (meta, text) in enumerate(zip_longest(_items(index, "item"), _items(texts, "item"))):
        if not meta or not text or meta["row_idx"] != i or text["row_idx"] != i:
            raise ValueError(f"Chunk alignment error at row {i}")
        yield {**meta, "raw_text": text["raw_text"]}


def _build_chunks(db, files):
    db.execute(
        "CREATE TABLE chunks (row INTEGER PRIMARY KEY, doc TEXT, part INTEGER, title TEXT, text TEXT)"
    )
    db.executemany(
        "INSERT INTO chunks VALUES (?,?,?,?,?)",
        (
            (c["row_idx"], c["doc_id"], c["chunk_idx"], c["paper_title"], c["raw_text"])
            for c in raw_chunks(*files)
        ),
    )
    if not db.execute("SELECT 1 FROM chunks LIMIT 1").fetchone():
        raise ValueError("Empty chunk index")


def _build_postings(db, files):
    """Store exact precomputed BM25 contributions. BM25 and dense row orders can differ."""
    import numpy as np

    source, index = files
    row_ids, duplicates = {}, defaultdict(list)
    for c in _items(index, "item"):
        key = c["doc_id"], c["chunk_idx"]
        if key in row_ids:
            duplicates[key].append(c["row_idx"])
        else:
            row_ids[key] = c["row_idx"]
    avg = next(_items(source, "avgdl"))
    count = next(_items(source, "total_docs"))
    idf = next(_items(source, "idf"))
    postings = defaultdict(lambda: array("I"))
    lengths = np.empty(count, dtype=np.float64)
    rows = np.empty(count, dtype=np.int64)
    n = 0
    for i, record in enumerate(_items(source, "tf_records.item")):
        key = record["doc_id"], record["chunk_idx"]
        rows[i] = row_ids.pop(key) if key in row_ids else duplicates[key].pop(0)
        lengths[i] = record["doc_len"]
        for term, freq in record["term_freqs"].items():
            postings[term].extend((i, freq))
        n += 1
    if n != count or not n or row_ids or any(duplicates.values()):
        raise ValueError("Inconsistent number of BM25 chunks")
    del row_ids, duplicates
    # The original implementation uses k1=1.5, b=0.75, including repeated query terms.
    normalizer = 1.5 * (0.25 + 0.75 * lengths / avg)
    db.execute("CREATE TABLE terms (term TEXT PRIMARY KEY, rows BLOB, scores BLOB) WITHOUT ROWID")
    while postings:
        term, buf = postings.popitem()
        pair = np.frombuffer(buf, dtype=np.uint32).reshape(-1, 2)
        ix, tf = pair.T
        scores = idf[term] * (tf * 2.5) / (tf + normalizer[ix])
        db.execute(
            "INSERT INTO terms VALUES (?,?,?)",
            (term, rows[ix].astype("<i8").tobytes(), scores.astype("<f8").tobytes()),
        )


def _cache(dest, files, build):
    signature = json.dumps([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files])
    if dest.exists():
        with closing(sqlite3.connect(dest)) as db:
            if db.execute("SELECT signature FROM source").fetchone()[0] == signature:
                return sqlite3.connect(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    print(f"Building {dest.name} once. This can take several minutes.", file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp) / dest.name
        with closing(sqlite3.connect(temp)) as db, db:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("CREATE TABLE source(signature TEXT)")
            db.execute("INSERT INTO source VALUES (?)", (signature,))
            build(db, files)
        os.replace(temp, dest)
    return sqlite3.connect(dest)


def _verified_digest(path, expected, cache):
    """Stream each large file once and invalidate on replacement or modification."""
    st = path.stat()
    stamp = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected]
    marker = cache / ("lora-" + path.name + ".json")
    if marker.is_file() and marker.read_bytes() == json.dumps(stamp).encode():
        return
    if file_sha256(path) != expected:
        raise ValueError(f"LoRA checksum mismatch for {path}. Download the domain again.")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tmp_path = Path(tmp) / "stamp"
        tmp_path.write_text(json.dumps(stamp))
        os.replace(tmp_path, marker)


def _verify_lora(root, domain, files, cache):
    """Check both document shards against the query adapter before the first search."""
    import numpy as np

    manifest = root / "indices/dense_manifest.json"
    index, texts, first, mapping, config, weights = files
    second = first.with_name("chunk256_embeddings_part2.npy")
    for path in (second, manifest):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Repeat download for {domain} and qwen3-lora.")
    data = json.loads(manifest.read_bytes())
    meta = data.get("qwen3_lora", {})
    if (
        meta.get("checkpoint") != "checkpoint-404"
        or meta.get("base_model") != QWEN
        or meta.get("revision") != QWEN_REVISION
        or meta.get("row_order") != "shared"
        or meta.get("adapter_tensors") != 504
    ):
        raise ValueError("Unverified LoRA index. Download qwen3-lora again from HughieHu/SAGE.")
    layout = data["domains"][domain]
    parts = layout["parts"]["qwen3-lora/augmented"]
    for path, expected in (
        (config, meta["config_sha256"]),
        (weights, meta["adapter_sha256"]),
        (index, layout["chunk_index_sha256"]),
        (texts, layout["chunk_texts_sha256"]),
        (second, parts["second_sha256"]),
        (first, parts["first_sha256"]),
    ):
        _verified_digest(path, expected, cache)
    order = np.load(mapping, mmap_mode="r", allow_pickle=False)
    if order.dtype.kind not in "iu" or not np.array_equal(order, np.arange(layout["base_rows"])):
        raise ValueError("LoRA row map is stale. Download qwen3-lora again from HughieHu/SAGE.")
    return layout


class Encoder:
    def __init__(self, name, adapter, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        if name == "reasonir":
            self.model = AutoModel.from_pretrained(
                REASON, trust_remote_code=True, torch_dtype=dtype
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                QWEN, revision=QWEN_REVISION, padding_side="left"
            )
            if name == "qwen3-lora":
                from transformers import AutoModelForCausalLM
                from peft import PeftModel
                from safetensors.torch import load_file

                # PEFT keys include model.layers. Attach to the LM before extracting its backbone.
                base = AutoModelForCausalLM.from_pretrained(
                    QWEN, revision=QWEN_REVISION, torch_dtype=dtype
                )
                adapted = PeftModel.from_pretrained(base, str(adapter), low_cpu_mem_usage=True)
                weights = load_file(str(Path(adapter) / "adapter_model.safetensors"))
                params = dict(adapted.named_parameters())
                if len(weights) != 504:
                    raise ValueError("Expected the 504 SAGE LoRA tensors")
                for key, expected in weights.items():
                    actual = params.get(key.removesuffix(".weight") + ".default.weight")
                    if actual is None or actual.is_meta:
                        raise ValueError(f"Missing SAGE adapter parameter: {key}")
                    value = actual.detach().cpu()
                    # PEFT can round to the base dtype before casting adapters to float32.
                    if not (
                        torch.equal(value, expected)
                        or torch.equal(value, expected.to(dtype).to(value.dtype))
                    ):
                        raise ValueError(f"Adapter parameter was not loaded correctly: {key}")
                del weights, params, value, actual
                self.model = adapted.merge_and_unload().model
            else:
                self.model = AutoModel.from_pretrained(
                    QWEN, revision=QWEN_REVISION, torch_dtype=dtype
                )
        self.model.to(self.device).eval()

    def encode(self, texts, query=False):
        import torch
        import numpy as np

        with torch.inference_mode():
            if self.name == "reasonir":
                vectors = self.model.encode(
                    texts,
                    instruction=REASON_INSTRUCTION if query else "<|embed|>\n",
                    max_length=512 if query else 4096,
                )
                if torch.is_tensor(vectors):
                    vectors = vectors.float().cpu().numpy()
                return np.asarray(vectors, dtype="float32").reshape(len(texts), -1)
            if query:
                texts = [f"Instruct: {INSTRUCTION}\nQuery: {s}" for s in texts]
            tokens = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512 if query else 8192,
                return_tensors="pt",
            ).to(self.device)
            vectors = self.model(**tokens).last_hidden_state[:, -1]
            return torch.nn.functional.normalize(vectors, dim=1).float().cpu().numpy()


class Retriever:
    def __init__(
        self, root, domain, name="bm25", variant=None, device=None, encoder=None, matrix=None
    ):
        import numpy as np

        root = Path(root)
        files = [root / p for p in paths(domain, name, variant)]
        self.extra = None
        if matrix:
            if name == "bm25":
                raise ValueError("A custom matrix requires a dense encoder")
            files[2] = Path(matrix)
            if name == "qwen3-lora":
                del files[3]
        for f in files:
            if not f.is_file():
                raise FileNotFoundError(
                    f"Missing {f}. Run the download command for {domain} and {name}."
                )
        index, texts, source = files[:3]
        cache = root / ".sage-cache" / domain
        lora = None
        if name == "qwen3-lora" and not matrix:
            lora = _verify_lora(root, domain, files, cache)
        self.chunks = _cache(cache / "chunks-v1.db", [index, texts], _build_chunks)
        self.postings = None
        if name == "bm25":
            filename = "bm25-augmented-v1.db" if variant == "augmented" else "bm25-v1.db"
            self.postings = _cache(cache / filename, [source, index], _build_postings)
            self.count = self.chunks.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        else:
            self.matrix = np.load(source, mmap_mode="r", allow_pickle=False)
            count = self.chunks.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if self.matrix.ndim != 2:
                raise ValueError("Expected a two-dimensional embedding matrix")
            if lora is not None and (
                count != lora["rows"] or len(self.matrix) != lora["base_rows"]
            ):
                raise ValueError("LoRA matrix rows do not match the shared chunk table")
            if not matrix and count > len(self.matrix):
                # Appended rows are already in shared order, including the LoRA shard.
                part = source.with_name("chunk256_embeddings_part2.npy")
                if not part.is_file():
                    raise FileNotFoundError(
                        f"Missing {part}. Repeat download with the matching domain and variant."
                    )
                self.extra = np.load(part, mmap_mode="r", allow_pickle=False)
                if self.extra.shape != (count - len(self.matrix), self.matrix.shape[1]):
                    raise ValueError("Additional embeddings do not match the chunk table")
                manifest = root / "indices/dense_manifest.json"
                if lora is None and manifest.exists():
                    domain_info = json.loads(manifest.read_bytes())["domains"][domain]
                    selected = variant or ("augmented" if name == "qwen3-lora" else "raw")
                    part_info = domain_info["parts"][name + "/" + selected]
                    if (
                        domain_info["rows"] != count
                        or domain_info["base_rows"] != len(self.matrix)
                        or file_sha256(part) != part_info["second_sha256"]
                        or file_sha256(index) != domain_info["chunk_index_sha256"]
                    ):
                        raise ValueError("Mismatched dense release files. Download a fresh snapshot.")
            elif count != len(self.matrix):
                raise ValueError("Dense embedding rows do not match the chunk table")
            self.encoder = encoder or Encoder(name, root / "retriever/qwen3-lora", device)

    def close(self):
        self.chunks.close()
        if self.postings is not None:
            self.postings.close()

    def search(self, query, k=5):
        import numpy as np

        if self.postings is not None:
            totals = np.zeros(self.count, dtype=np.float64)
            for word in re.findall(r"[a-z0-9]+", query.lower()):
                data = self.postings.execute(
                    "SELECT rows,scores FROM terms WHERE term=?", (word,)
                ).fetchone()
                if data:
                    totals[np.frombuffer(data[0], "<i8")] += np.frombuffer(data[1], "<f8")
            candidates = np.flatnonzero(totals > 0)
            ranking = candidates[np.argsort(-totals[candidates], kind="stable")]
        else:
            vector = self.encoder.encode([query], query=True)[0]
            if not np.isfinite(vector).all() or not np.linalg.norm(vector):
                raise ValueError("Invalid query vector")
            query_vector = vector / np.linalg.norm(vector)
            scores = self.matrix @ query_vector
            if self.extra is not None:
                scores = np.concatenate((scores, self.extra @ query_vector))
            ranking = np.argsort(-scores, kind="stable")
        seen, hits = set(), []
        for i in ranking:
            doc, title, text = self.chunks.execute(
                "SELECT doc,title,text FROM chunks WHERE row=?", (int(i),)
            ).fetchone()
            if doc not in seen:
                seen.add(doc)
                hits.append({"doc_id": doc, "title": title, "snippet": text})
                if len(hits) == k:
                    break
        return hits
