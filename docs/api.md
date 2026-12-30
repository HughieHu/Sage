# Evaluate a model through an API

Run all commands from the [repository root](../README.md). Use a fresh output file for each setting. The model endpoint receives the question and, for corpus search, retrieved titles and short excerpts. The rewriter receives a search intent or query. Use endpoints appropriate for the data you send.

## 1. Connect a model

Set these variables in your shell. The base URL includes the API prefix and omits the final endpoint path. Omit a key only when your server accepts unauthenticated requests.

```bash
export MODEL_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4.1-mini"
export MODEL_API_KEY="$OPENAI_API_KEY"
python -m sage_eval doctor
```

For a local model, supply its served name and a URL such as `http://127.0.0.1:8000/v1`. The doctor sends a short chat request. It does not probe web search or download any index.

## 2. Choose a search backend

### SAGE corpus

```bash
python -m pip install -r requirements.txt
python -m sage_eval download --domain computer_science --retriever bm25
python -m sage_eval search --domain computer_science --retriever bm25 "video editing"
python -m sage_eval run --domain computer_science --task short --retriever bm25 \
  --rounds 3 --top-k 5 --limit 2 --output runs/bm25.jsonl
python -m sage_eval score runs/bm25.jsonl --domain computer_science --task short --limit 2
```

For [augmented BM25](retrieval.md#augmented-bm25), pass `--variant augmented` to `download`, `search` and `run`. Use a new predictions file. Query rewriting is a separate option controlled by `--rewrite`.

The planner uses `POST /chat/completions` and produces `{"query":"...","intent":"..."}`. The first search is required. Later turns may stop with `{"done":true}`. Each round retrieves at most `--top-k` distinct papers. The reader sees one snippet of up to 600 characters per document and returns a JSON array under `selected_titles`. The reader prompt asks for 1–2 titles on short questions and around 15–20 on open questions. These are prompt targets. The scorer uses the full final selection.

The default is one search and five papers. With three rounds, one question can use up to three planner calls plus a final reader call. A rewriter adds one call per search. Set `--task all` to process both tasks for a domain. See [dense backends](retrieval.md) for Qwen3, ReasonIR and LoRA.

### Existing search service

Use the full search URL, including its path. This mode requires no local index.

```bash
export SEARCH_URL="http://127.0.0.1:8090/search"
# Set SEARCH_API_KEY separately if your service requires bearer authentication.
python -m sage_eval run --domain healthcare --task open --retriever remote \
  --limit 1 --output runs/remote.jsonl
```

The service receives a JSON POST such as

```json
{"query":"chest radiograph transformer","domain":"healthcare","top_k":5}
```

and should return papers in rank order.

```json
{"results":[{"doc_id":"doc_001","title":"Example paper","snippet":"Relevant passage."}]}
```

### Provider-managed web search

```bash
python -m sage_eval run --domain healthcare --task open --retriever web \
  --limit 1 --output runs/web-open.jsonl
```

This mode requires a [Responses API with web search](https://platform.openai.com/docs/guides/tools-web-search). The runner requests the `web_search` tool and checks that a search completed. The provider controls search depth, so omit `--rounds` and `--top-k`. The same exact-title scorer runs on the returned selection. Keep these results separate from evaluations using fuzzy title matching or different web tools.

## 3. Turn on query rewriting

[The rewriter](../sage_eval/rewrite.py) is an API port of the SAGE query generator. Point it at a chat-completions service hosting [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) or another compatible model. Supply its key through `REWRITE_API_KEY` if needed.

```bash
export REWRITE_BASE_URL="http://127.0.0.1:8001/v1"
export REWRITE_NAME="Qwen/Qwen3-4B-Instruct-2507"
python -m sage_eval doctor --rewrite
python -m sage_eval run --domain computer_science --task short --retriever bm25 \
  --rounds 3 --top-k 5 --limit 2 --rewrite --output runs/bm25-rewritten.jsonl
```

The planner provides a short public description of its information need. The rewriter generates a single natural-language search query at temperature 0 with up to 256 output tokens. Without an intent it rewrites the keyword query directly. An empty rewrite falls back to the original. No hidden model state is required. The intent can add information beyond the original keywords.

For local or remote corpus search, the search service receives the rewritten string. The output records `searches[].query`, `searches[].search_query` and the titles returned. In web mode the model receives a suggested initial query. The provider chooses its actual tool calls.

## 4. Resume and report

Each completed question is written immediately as one JSON line. If a call fails or the model produces invalid JSON, fix the endpoint and repeat the command with `--resume`. Use the same data revision, endpoints, model names, search settings and split. The runner checks IDs and recorded settings before skipping completed questions.

To score a full run, concatenate disjoint prediction files from the four domains, each with both tasks and no limit. Keep separate files for different methods.

```bash
cat runs/computer_science.jsonl runs/healthcare.jsonl runs/humanities.jsonl \
  runs/natural_science.jsonl > runs/full.jsonl
python -m sage_eval score runs/full.jsonl
```

Report each task's four domain scores, macro average, question counts, model and index revisions, search budget and rewriting setting. A partial run with `--limit` is a smoke test.
