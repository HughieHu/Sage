"""Deterministic, paper-level metrics on the final selection. Standard library only."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = ("computer_science", "healthcare", "humanities", "natural_science")
TASKS = {"short": "Sage_Short_Form_Questions", "open": "Sage_Open_Ended_Questions"}
METRICS = {"short": "EM", "open": "WR"}


def normalize(title):
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Expected a non-empty paper title")
    return title.strip().lower()


@dataclass(frozen=True)
class Question:
    id: str
    task: str
    domain: str
    text: str
    weights: dict

    def score(self, selected_titles):
        if not isinstance(selected_titles, list):
            raise ValueError(f"{self.id}: selected_titles must be a list of titles")
        selected = {normalize(t) for t in selected_titles}
        return sum(self.weights.get(t, 0) for t in selected) / sum(self.weights.values())


def questions(task="all", domain="all", limit=None, root=ROOT):
    """IDs are one-based positions in each file, even for repeated question strings."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    result = []
    for name, folder in TASKS.items():
        if task not in ("all", name):
            continue
        for field in DOMAINS:
            if domain not in ("all", field):
                continue
            rows = json.loads((root / folder / (field + ".json")).read_text(encoding="utf8"))
            if name == "open":
                rows = rows["questions"]
            for i, row in enumerate(rows[:limit], 1):
                key = f"{name}/{field}/{i:03d}"
                gt = row["ground_truth"]
                if name == "short":
                    text = row["complete_query"]
                    weights = {normalize(gt["title"]): 1}
                else:
                    text = row["question"]
                    weights = {normalize(p["title"]): 1 for p in gt["relevant"]}
                    weights.update({normalize(p["title"]): 2 for p in gt["most_relevant"]})
                if not weights or not text.strip():
                    raise ValueError(f"Missing query or gold for {key}")
                result.append(Question(key, name, field, text, weights))
    if not result:
        raise ValueError("No questions matched the requested split")
    return result


def predictions(path):
    out = {}
    with Path(path).open(encoding="utf8") as src:
        for i, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise ValueError(f"Line {i}: expected a prediction object with a string id")
            key = row["id"]
            if key in out:
                raise ValueError(f"Duplicate prediction for {key}")
            titles = row.get("selected_titles")
            if not isinstance(titles, list):
                raise ValueError(f"Line {i}: supply selected_titles, including [] for no answer")
            for t in titles:
                normalize(t)
            out[key] = titles
    return out


def evaluate(items, answers, allow_missing=False):
    ids = {q.id for q in items}
    unknown = set(answers) - ids
    missing = ids - set(answers)
    if unknown:
        raise ValueError(f"ID outside the requested split: {min(unknown)}")
    if missing and not allow_missing:
        raise ValueError(
            f"{len(missing)} missing predictions, first: {min(missing)}. "
            "Match the split flags or use --allow-missing to count them as zero."
        )
    groups = defaultdict(lambda: defaultdict(list))
    for q in items:
        groups[q.task][q.domain].append(q.score(answers.get(q.id, [])))
    report = {}
    for task, domains in groups.items():
        means = {name: 100 * mean(vals) for name, vals in domains.items()}
        report[task] = {
            "metric": METRICS[task],
            "macro_percent": round(mean(means.values()), 6),
            "n": sum(map(len, domains.values())),
            "missing": sum(q.id in missing for q in items if q.task == task),
            "domains": {
                d: {"n": len(domains[d]), "percent": round(v, 6)} for d, v in means.items()
            },
        }
    return report
