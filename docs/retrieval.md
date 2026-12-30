# SAGE retrieval and corpus augmentation

The [unified Hugging Face dataset](https://huggingface.co/datasets/HughieHu/SAGE/tree/main) holds the corpus, retrieval indices, shared chunk data, adapter, questions and evaluation code. The base models remain available from their respective authors. Run the commands below from the [GitHub checkout](../README.md).

## Download only the files you need

```bash
python -m pip install -r requirements.txt
python -m sage_eval download --domain computer_science --retriever bm25 --dry-run
python -m sage_eval download --domain computer_science --retriever bm25
python -m sage_eval search --domain computer_science --retriever bm25 "optical flow video editing"
```

Use `--assets PATH` consistently to change the default `assets/` directory. Pass `--revision v1.0.0` to `download` to pin the dataset to the matching release.

| Download choice | Files fetched for the specified domain |
|---|---|
| `--retriever corpus` | Markdown shards and the paper metadata file |
| `--retriever catalog` | Only the chunk index with titles and document IDs |
| `--retriever chunks` | Shared chunk text, chunk table and paper metadata for augmentation |
| `--retriever bm25` | Shared chunk files and one BM25 index, default `--variant raw` |
| `--retriever qwen3` or `reasonir` | Shared chunk files and both matrix parts and the dense manifest, default `--variant raw` |
| `--retriever adapter` | Just the portable configuration and adapter weights, shared across domains |
| `--retriever qwen3-lora` | Adapter, shared chunk files, both matrix parts, dense manifest and identity row map |
| `--retriever all --corpus` | Every retrieval asset and the Markdown corpus for that domain |

`--corpus` adds Markdown and metadata to a retrieval download. Search uses the precomputed chunks and does not require the Markdown shards.

### File layout

```text
corpus/<domain>/<shard>.json
metadata/<domain>_mapping.json
chunk_meta/<domain>/chunk256_merged_index.json
chunk_meta/<domain>/chunk256_merged_texts.json
indices/bm25/<domain>/bm25_chunk256_merged.json
indices/bm25/augmented/<domain>/bm25_chunk256_merged.json
indices/qwen3/{raw,augmented}/<domain>/{chunk256_embeddings,chunk256_embeddings_part2}.npy
indices/reasonir/{raw,augmented}/<domain>/{chunk256_embeddings,chunk256_embeddings_part2}.npy
indices/qwen3-lora/augmented/<domain>/{chunk256_embeddings,chunk256_embeddings_part2,row_to_chunk}.npy
indices/dense_manifest.json
retriever/qwen3-lora/{adapter_config.json,adapter_model.safetensors}
```

The corpus contains 187,740 records across 1,513 shards. Healthcare contributes 52,106 records with 48,159 distinct document IDs. There are 183,793 distinct (domain, document ID) pairs and 167,905 globally distinct IDs. Historical duplicates remain in the corpus to preserve index compatibility. Join the shard's `id` to metadata's `doc_id`. For a specific occurrence use `hf_batch` and `hf_index`.

Each search returns the best matching chunk for each of the top distinct papers. BM25 tokenizes lowercase ASCII alphanumerics and uses the published IDF and document lengths with k1 = 1.5 and b = 0.75. The first local query streams JSON into a reusable SQLite cache under `assets/.sage-cache/`. Budget several additional GB of disk space and RAM for cache construction. Dense searches memory-map both parts and rank all rows together. One 4,096-dimensional float32 matrix occupies 14.6–23.2 GB, depending on the domain.

## Augmented BM25

The [augmented index](https://huggingface.co/datasets/HughieHu/SAGE/tree/main/indices/bm25/augmented) contains one file per domain. Together the files occupy 15.35 GB. The [augmented manifest](https://huggingface.co/datasets/HughieHu/SAGE/blob/main/indices/bm25/augmented/manifest.json) and [raw manifest](https://huggingface.co/datasets/HughieHu/SAGE/blob/main/indices/bm25/manifest.json) list SHA-256 checksums, chunk counts and mean token lengths.

```bash
python -m sage_eval download --domain computer_science --retriever bm25 --variant augmented
python -m sage_eval search --domain computer_science --retriever bm25 --variant augmented "optical flow video editing"
# Set MODEL_* as described in the API guide before running an agent.
python -m sage_eval run --domain computer_science --task short --retriever bm25 --variant augmented --limit 2 --rounds 3 --output runs/bm25-augmented.jsonl
python -m sage_eval score runs/bm25-augmented.jsonl --domain computer_science --task short --limit 2
```

The final `term_keywords_meta_2x` pipeline indexes each passage with its available paper metadata, neighboring sentences and two copies of its extracted terms. These tokens contribute to BM25 term frequencies, IDF and length normalization. Both variants return original passages from the same chunk files. Switching variants preserves both local posting caches. Existing raw paths still work.

Use `--variant raw` for the baseline. To also rewrite queries, [configure the rewriter](api.md#3-turn-on-query-rewriting) and pass `--rewrite` to `run`. Use separate output files, the same questions and the same search budget for each comparison.

## Dense retrieval

```bash
python -m pip install -r requirements-dense.txt
python -m sage_eval download --domain humanities --retriever qwen3 --variant augmented
python -m sage_eval search --domain humanities --retriever qwen3 --variant augmented \
  "archives and historical memory"
# Set MODEL_* and REWRITE_* as in the API guide.
python -m sage_eval run --domain humanities --task open --retriever qwen3 \
  --variant augmented --rounds 3 --rewrite --limit 1 --output runs/joint.jsonl
```

Use `--variant raw` for the original index. Replace `qwen3` with `reasonir` in both commands to use ReasonIR. The [query encoders](../sage_eval/retrieval.py) apply each model's instruction, limit queries to 512 tokens and use inner product with the normalized query. Qwen3 uses last-token pooling. ReasonIR uses its own `encode` method and loads the model authors' custom code. Review [ReasonIR-8B](https://huggingface.co/reasonir/ReasonIR-8B) before running it. The default device is CUDA if available and CPU otherwise. Model files download separately on first use.

## Build the final augmented corpus

[The implementation](../sage_eval/augment.py) starts from the released 256-word chunks so a new matrix stays aligned with the shared table. It uses only the final SAGE representation.

1. Give the extractor the previous, center and next chunks from the same paper when available. Ask for technical terms in the center chunk. On a recognized context-length error, retry with just the center chunk.
2. Prefix the title and available authors, year and venue. Include the previous chunk's last sentence and the next chunk's first sentence when present.
3. Repeat the extracted term line twice and append the unchanged center text. The snippet displayed to the reader still comes from the original chunk.

The term service must implement chat completions. The original extractor is [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct). Sampling uses temperature 0.3, top-p 0.8 and a 256-token output budget. A complete domain requires **893,215 to 1,414,556 chunk requests** before retries. Use a small sample first. Set `TERM_API_KEY` if required.

```bash
python -m sage_eval download --domain humanities --retriever chunks
export TERM_BASE_URL="http://127.0.0.1:8002/v1"
export TERM_NAME="Qwen/Qwen3-Next-80B-A3B-Instruct"
python -m sage_eval augment --domain humanities --limit 3 --output runs/preview.jsonl
```

For a full rebuild on an appropriately provisioned service, omit the limit. Each completed row is saved. Repeat the same command with `--resume` after an interruption.

```bash
python -m sage_eval augment --domain humanities --workers 4 --output runs/humanities-aug.jsonl
```

If you already have a term cache, pass `--terms PATH` instead of configuring a term service. Its JSON shape is `{"doc_id_here":{"0":{"terms":"term one, term two"}}}`. Missing entries omit the term lines. Output JSONL preserves `row_idx`, `doc_id`, `chunk_idx`, `terms` and `text_for_embedding`. Fresh extraction and updated metadata can change embeddings relative to the archived runs.

## Search with the SAGE adapter

The default `qwen3-lora` retriever uses the augmented index. All 4,937,850 document rows and the query encoder use checkpoint-404 on the same Qwen3-Embedding-8B revision. Run the download command again to refresh an existing cache. The first search checks the document matrices, chunk files and adapter against the [dense manifest](https://huggingface.co/datasets/HughieHu/SAGE/blob/main/indices/dense_manifest.json). This reads the full matrix once. Subsequent searches reuse the check for unchanged files.

```bash
python -m sage_eval download --domain humanities --retriever qwen3-lora --revision v1.0.0
python -m sage_eval search --domain humanities --retriever qwen3-lora "archives and historical memory"
```

After [configuring the API](api.md), evaluate with the same retriever. Query rewriting is opt-in with `--rewrite`.

```bash
python -m sage_eval run --domain humanities --task open --retriever qwen3-lora \
  --rounds 3 --limit 1 --output runs/humanities-lora.jsonl
```

## Encode documents with the adapter

Use the [SAGE PEFT adapter](https://huggingface.co/HughieHu/SAGE-Qwen3-LoRA) on top of [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B).

To use your own inputs, encode the **full** domain JSONL in shared chunk order and pass the resulting matrix to search or evaluation. Omit `--matrix` to use the published vectors.

```bash
python -m pip install -r requirements-dense.txt
python -m sage_eval download --domain humanities --retriever adapter
python -m sage_eval encode --retriever qwen3-lora \
  --input runs/humanities-aug.jsonl --output runs/humanities-lora.npy --batch-size 4
python -m sage_eval search --domain humanities --retriever qwen3-lora \
  --matrix runs/humanities-lora.npy "archives and historical memory"
python -m sage_eval run --domain humanities --task open --retriever qwen3-lora \
  --matrix runs/humanities-lora.npy --limit 1 --output runs/lora.jsonl
```

To isolate the adapter effect, use `--retriever qwen3` with the **same JSONL**, a different matrix path and otherwise identical settings. Pass `--variant augmented` when evaluating that new Qwen3 matrix.

### Matrix layout

Every dense retriever concatenates its two matrix parts in shared chunk order. First-part row `i` corresponds to shared row `i`. In the second part, local row `j` corresponds to shared row `len(first_part) + j`. The LoRA file `row_to_chunk.npy` is an identity mapping for clients that read a separate first-part map. A custom `--matrix` is a single array in shared order.

The LoRA build uses the published chunk text, original indexing titles, metadata available at indexing time, adjacent sentences and the saved term lists. It uses BF16 inference, the last non-padding token, L2 normalization and float32 storage. Later metadata additions and fresh term extraction can change the input. For a controlled adapter ablation, use the same rendered inputs, precision and query settings for both encoders.
