<h1 align="center">SAGE: Benchmarking and Improving Scientific Literature Retrieval for Deep Research Agents</h1>
<p align="center">Tiansheng Hu · Yilun Zhao · Canyu Zhang · Kaiyan Zhang · Arman Cohan · Chen Zhao</p>
<p align="center">
  <a href="https://huggingface.co/datasets/HughieHu/SAGE"><img src="https://img.shields.io/badge/Hugging_Face-Corpus_and_indices-ffcc4d" alt="Corpus and indices"></a>
  <a href="https://huggingface.co/HughieHu/SAGE-Qwen3-LoRA"><img src="https://img.shields.io/badge/Hugging_Face-Retrieval_adapter-ffcc4d" alt="Retrieval adapter"></a>
</p>
<p align="center">
  <a href="#score-predictions">Score predictions</a> &middot;
  <a href="#evaluate-an-api-model">Evaluate a model</a> &middot;
  <a href="docs/api.md">API and query rewriting</a> &middot;
  <a href="docs/retrieval.md">Retrieval and augmentation</a>
</p>

SAGE (**S**cientific **AG**entic retrieval **E**valuation) tests how well deep research agents find scientific papers on the web and in a fixed corpus. Its **1,200 questions** span computer science, healthcare, humanities and natural science.

| Task | What the agent must find | Metric |
|---|---|---|
| 600 short-form questions | One paper matching clues from metadata, figures or tables, and shared references | Exact Match (EM) |
| 600 open-ended questions | Two seed papers and selected references they share, given a research scenario | Weighted Recall (WR) |

**Query-Corpus Joint Augmentation (§5.1).** Agents often search with keywords. We [rewrite each search](docs/api.md#3-turn-on-query-rewriting) as a natural-language query and [enrich each passage](docs/retrieval.md#build-the-final-augmented-corpus) with bibliographic metadata, neighboring sentences and scientific terms. With DR Tulu and Qwen3-Embedding-8B at *k* = 5, Table 5 reports an increase in short-form EM from 33.9% to 44.4% and in open-ended WR from 31.4% to 32.6%.

**[SAGE v1.0.0](https://github.com/HughieHu/Sage/releases/tag/v1.0.0)** pairs the benchmark code with the [Hugging Face dataset](https://huggingface.co/datasets/HughieHu/SAGE/tree/v1.0.0).

## Score predictions

Use Python 3.10 or newer. The scorer works offline with just the standard library.

```bash
git clone --branch v1.0.0 https://github.com/HughieHu/Sage.git
cd Sage
python -m sage_eval score examples/predictions.jsonl --domain computer_science --limit 1
```

The [two hand-written examples](examples/predictions.jsonl) give **100% EM** and **37.5% weighted recall**. The second selection finds one two-point paper and one one-point paper out of eight available points.

For your own run, export the questions without labels. Save one prediction per question as JSON Lines.

```bash
python -m sage_eval queries --output runs/questions.jsonl
# Run your agent on runs/questions.jsonl, then score its predictions.
python -m sage_eval score runs/predictions.jsonl
```

```json
{"id":"short/computer_science/001","selected_titles":["ReConcile: Round-Table Conference Improves Reasoning via Consensus among Diverse LLMs"]}
```

- Use the one-based position within each file. Keep repeated question strings as separate rows with their own IDs. A question with no selected papers should have `"selected_titles": []`.
- Include the paper titles from the **final answer and its citations** in `selected_titles`. Search results alone earn no credit. The scorer trims outer whitespace, lowercases titles and removes duplicates. Punctuation and internal whitespace are preserved.
- **Short-form EM** is 1 when the target title occurs in the final selection, and 0 otherwise.
- **Open-ended WR** is the sum of weights of matched gold titles divided by the sum over all gold titles. Each `most_relevant` title has weight 2 and each remaining `relevant` title has weight 1. A title in both tiers counts once at weight 2.
- Average within each domain, then take the unweighted mean of domain scores separately for EM and WR. The JSON report includes percentages, counts and missing rows.
- Use the same `--task`, `--domain` and `--limit` for export and scoring. A limit applies per task per domain. Duplicate or out-of-scope IDs fail validation. Missing predictions fail by default. Use `--allow-missing` to count them as zero.

The scorer computes **raw Weighted Recall** as reported in Tables 2 and 3.

Run the local tests after installing `requirements.txt` with `python -m unittest discover -s tests -v`. They use a loopback mock API and tiny retrieval fixtures.

## Evaluate an API model

The [API runner](docs/api.md) accepts a chat-completions endpoint for planning and title selection. It can search a local SAGE index or a remote search service. Providers supporting the Responses API with web search can also run a web baseline.

```bash
export MODEL_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4.1-mini"
export MODEL_API_KEY="$OPENAI_API_KEY"
python -m sage_eval doctor

# Web baseline, one short-form question, no corpus download
python -m sage_eval run --retriever web --task short --domain computer_science \
  --limit 1 --output runs/web.jsonl
```

For a corpus run, start with BM25. Downloading just the computer science BM25 files and chunk data takes about 6.4 GB. The first search builds a local SQLite cache and needs additional disk and memory. API requests may incur charges.

```bash
python -m pip install -r requirements.txt
python -m sage_eval download --retriever bm25 --domain computer_science
python -m sage_eval run --retriever bm25 --domain computer_science --task open \
  --rounds 3 --top-k 5 --limit 1 --output runs/corpus.jsonl
```

To use [augmented BM25](docs/retrieval.md#augmented-bm25), add `--variant augmented` to both `download` and `run`. The default uses raw passages.

Add `--rewrite` and [configure a rewriter](docs/api.md#3-turn-on-query-rewriting) before running corpus search. In the paper, Qwen3-4B rewrites a query using the agent's preceding reasoning (Figure 13). The API runner uses the planner's explicit `intent` field and falls back to the keyword query when that field is empty. Report the model, prompts and search budget with your results.

## Benchmark files

| Domain | Short-form | Open-ended |
|---|---:|---:|
| Computer science | [150](Sage_Short_Form_Questions/computer_science.json) | [150](Sage_Open_Ended_Questions/computer_science.json) |
| Healthcare | [150](Sage_Short_Form_Questions/healthcare.json) | [150](Sage_Open_Ended_Questions/healthcare.json) |
| Humanities | [150](Sage_Short_Form_Questions/humanities.json) | [150](Sage_Open_Ended_Questions/humanities.json) |
| Natural science | [150](Sage_Short_Form_Questions/natural_science.json) | [150](Sage_Open_Ended_Questions/natural_science.json) |

Short-form JSON files are arrays with `complete_query`, paper identifiers, titles and `ground_truth`. Open-ended files wrap an array in `questions`. Each entry contains `question`, two reference papers, a generation plan and tiered `ground_truth`. Use only question text as model input. The export command excludes answers and construction metadata.

## Retrieval assets

[HughieHu/SAGE](https://huggingface.co/datasets/HughieHu/SAGE) brings the Markdown corpus, metadata, chunk mappings, indices, retrieval code and [PEFT adapter](https://huggingface.co/HughieHu/SAGE-Qwen3-LoRA) together. The full snapshot is approximately **452 GB**. Use [selective downloads](docs/retrieval.md) for one domain and retriever at a time.

| Asset | Contents |
|---|---|
| Corpus | 187,740 domain records, 167,905 unique document IDs across domains, 1,513 JSON shards |
| Shared chunks | 4,937,850 rows split into 256-word passages, with text and document IDs |
| BM25 | Sparse retrieval over [original and augmented passages](docs/retrieval.md#augmented-bm25) |
| Qwen3-Embedding-8B and ReasonIR-8B | Original and augmented 4,096-dimensional document embeddings |
| Qwen3-LoRA | SAGE adapter and augmented passage vectors encoded with checkpoint-404 in all four domains |

**Local setup.** For a clean checkout, clone the repository with `--branch v1.0.0` and pass `--revision v1.0.0` to `download`. Use a fresh assets directory. Dense downloads include both matrix parts, which enter a single ranking.

Use `--retriever qwen3-lora` for both search and API evaluation. The document index and query encoder use the same [SAGE adapter](docs/retrieval.md#search-with-the-sage-adapter). Run the download command again if you have a cached copy.

```bash
python -m sage_eval download --domain humanities --retriever qwen3-lora --revision v1.0.0
python -m sage_eval search --domain humanities --retriever qwen3-lora "archives and historical memory"
```
