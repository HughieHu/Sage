import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from sage_eval.__main__ import main
from sage_eval import api, augment, retrieval
from sage_eval.metrics import Question, evaluate, predictions, questions
from sage_eval.rewrite import rewrite


class MetricsTests(unittest.TestCase):
    def test_example(self):
        example = Path(__file__).resolve().parents[1] / "examples/predictions.jsonl"
        results = evaluate(questions("all", "computer_science", 1), predictions(example))
        self.assertEqual(results["open"]["macro_percent"], 37.5)
        self.assertEqual(results["short"]["macro_percent"], 100.0)

    def test_release(self):
        data = questions()
        self.assertEqual(len({q.id for q in data}), 1200)
        self.assertEqual(len(data), 1200)
        gt = {q.id: list(q.weights) for q in data}
        scores = evaluate(data, gt)
        for task in ("short", "open"):
            self.assertEqual(scores[task]["n"], 600)
            self.assertEqual(scores[task]["macro_percent"], 100)
        self.assertIn("publication year is 2024", data[12].text)
        self.assertIn(
            "efficient pneumonia detection using vision transformers on chest x-rays",
            data[150 + 63].weights,
        )

    def test_scoring(self):
        q = Question("one", "short", "x", "", {"first": 1})
        self.assertEqual(q.score([" FIRST ", "first"]), 1)
        self.assertEqual(q.score(["first!"]), 0)
        w = Question("two", "open", "y", "", {"alpha": 2, "beta": 2, "gamma": 1})
        self.assertAlmostEqual(w.score([" ALPHA", "Gamma", "gamma", "unknown"]), 3 / 5)
        with self.assertRaises(ValueError):
            evaluate([q, w], {"one": []})
        with self.assertRaises(ValueError):
            evaluate([q], {"one": [], "bad": []})
        self.assertEqual(evaluate([q], {}, True)["short"]["macro_percent"], 0)

    def test_macro_is_over_domains(self):
        rows = [
            Question(str(i), "short", domain, "", {"x": 1})
            for i, domain in enumerate(("a", "a", "b"))
        ]
        self.assertEqual(
            evaluate(rows, {"0": [], "1": [], "2": ["x"]})["short"]["macro_percent"], 50
        )

    def test_no_candidate_pool_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "answer.jsonl"
            row = {"id": "a", "retrieved_titles": ["correct"], "selected_titles": []}
            file.write_text(json.dumps(row) + "\n")
            self.assertEqual(predictions(file), {"a": []})
            file.write_text(file.read_text() * 2)
            with self.assertRaises(ValueError):
                predictions(file)

    def test_final_augmentation(self):
        chunks = [
            dict(paper_title="A", raw_text=s) for s in ("First. Before!", "Middle", "After. Last.")
        ]
        text = augment.render(
            chunks, 1, {"authors": ["X", "Y"], "year": 2024, "venue": "ABC"}, "term"
        )
        self.assertEqual(
            text,
            'paper_title: "A"\nauthors: X, Y\nyear: 2024\nvenue: ABC\n'
            "Previous context: Before!\nNext context: After.\n"
            "Key terms: term\nKey terms: term\n\nMiddle",
        )


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.domain = "healthcare"
        index, texts, bm = [self.root / p for p in retrieval.paths(self.domain, "bm25")]
        for f in (index, texts, bm):
            f.parent.mkdir(parents=True, exist_ok=True)
        docs = [("a", "Alpha", 0), ("a", "Alpha", 1), ("b", "Beta", 0)]
        index.write_text(
            json.dumps(
                [
                    dict(row_idx=i, doc_id=d, paper_title=t, chunk_idx=c)
                    for i, (d, t, c) in enumerate(docs)
                ]
            )
        )
        texts.write_text(json.dumps([dict(row_idx=i, raw_text=f"snippet {i}") for i in range(3)]))
        bm.write_text(
            json.dumps(
                dict(
                    total_docs=3,
                    avgdl=3,
                    idf={"foo": 0.6},
                    tf_records=[
                        dict(
                            doc_id=docs[i][0],
                            chunk_idx=docs[i][2],
                            doc_len=3,
                            term_freqs={"foo": 3 - i},
                        )
                        for i in (2, 1, 0)
                    ],
                )
            )
        )

    def test_augment_from_cached_terms_and_resume(self):
        folder = self.root / "metadata"
        folder.mkdir()
        (folder / "healthcare_mapping.json").write_text(
            json.dumps([{"doc_id": "a", "authors": ["Y"]}, {"doc_id": "b", "year": 2024}])
        )
        terms = self.root / "terms.json"
        terms.write_text(json.dumps({"a": {"0": {"terms": "foo"}}}))
        output = self.root / "aug.jsonl"
        args = [
            "sage_eval",
            "augment",
            "--domain",
            "healthcare",
            "--assets",
            str(self.root),
            "--terms",
            str(terms),
            "--output",
            str(output),
            "--workers",
            "2",
        ]
        for flags in (["--limit", "1"], ["--resume"]):
            with patch("sys.argv", args + flags):
                main()
        rows = [json.loads(x) for x in output.read_text().splitlines()]
        self.assertEqual([x["row_idx"] for x in rows], [0, 1, 2])
        self.assertEqual(rows[0]["text_for_embedding"].count("Key terms: foo"), 2)
        self.assertNotIn("Previous context", rows[2]["text_for_embedding"])
        self.assertIn("year: 2024", rows[2]["text_for_embedding"])
        import numpy as np

        matrix = self.root / "test.npy"
        with patch.object(augment, "Encoder") as mock_encoder:
            mock_encoder.return_value.encode.side_effect = lambda group: np.ones((len(group), 4096))
            with patch(
                "sys.argv",
                [
                    "sage_eval",
                    "encode",
                    "--retriever",
                    "qwen3",
                    "--input",
                    str(output),
                    "--batch-size",
                    "2",
                    "--output",
                    str(matrix),
                ],
            ):
                main()
        self.assertEqual(np.load(matrix).shape, (3, 4096))

    def test_bm25_reordered_and_cached(self):
        for _ in range(2):
            with closing(retrieval.Retriever(self.root, self.domain)) as engine:
                results = engine.search("FOO!")
                self.assertEqual([h["title"] for h in results], ["Alpha", "Beta"])
                self.assertEqual(results[0]["snippet"], "snippet 0")
                self.assertEqual(engine.search("absent"), [])

    def test_augmented_bm25_is_opt_in(self):
        raw = retrieval.paths(self.domain, "bm25")
        aug = retrieval.paths(self.domain, "bm25", "augmented")
        self.assertEqual(retrieval.paths(self.domain, "bm25", "raw"), raw)
        self.assertEqual(raw[:2], aug[:2])
        self.assertEqual(raw[2], "indices/bm25/healthcare/bm25_chunk256_merged.json")
        self.assertEqual(aug[2], "indices/bm25/augmented/healthcare/bm25_chunk256_merged.json")
        # A metadata term occurs in only one augmented chunk, with the same raw snippet.
        index = json.loads((self.root / raw[2]).read_text())
        index["idf"]["venue"] = 1.4
        index["tf_records"][0]["term_freqs"]["venue"] = 2
        index["tf_records"][0]["doc_len"] += 2
        index["avgdl"] += 2 / 3
        target = self.root / aug[2]
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(index))
        for variant in (None, "augmented", "raw", "augmented"):
            with closing(retrieval.Retriever(self.root, self.domain, "bm25", variant)) as engine:
                results = engine.search("venue")
                if variant == "augmented":
                    self.assertEqual(results, [{"doc_id": "b", "title": "Beta", "snippet": "snippet 2"}])
                else:
                    self.assertEqual(results, [])
        with self.assertRaises(ValueError):
            retrieval.paths(self.domain, "bm25", "invalid")

    def test_bm25_download_selection(self):
        for name, variant, expected in [
            ("bm25", [], ["raw"]),
            ("bm25", ["--variant", "augmented"], ["augmented"]),
            ("all", [], ["raw", "augmented"]),
        ]:
            args = ["sage_eval", "download", "--domain", self.domain, "--retriever", name,
                    "--dry-run", *variant]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()) as output:
                main()
            paths = [p for p in output.getvalue().splitlines() if p.startswith("indices/bm25/")]
            self.assertCountEqual(paths, [retrieval.paths(self.domain, "bm25", v)[2] for v in expected])

    def test_catalog_uses_exact_titles_and_official_weights(self):
        qs = [
            Question("1", "open", self.domain, "", {"alpha": 2, "gam-ma": 1}),
            Question("2", "open", self.domain, "", {"alpha!": 1}),
            Question("3", "short", self.domain, "", {"beta": 1}),
        ]
        rows = retrieval.coverage(self.root, qs)["catalog_title_coverage"]
        self.assertEqual(rows["open"]["macro_coverage_percent"], 33.333333)
        self.assertEqual(rows["open"]["some_titles"], 1)
        self.assertEqual(rows["open"]["no_titles"], 1)
        self.assertEqual(rows["short"]["all_titles"], 1)

    def test_download_both_dense_parts(self):
        for name in ("qwen3", "reasonir", "qwen3-lora"):
            args = ["sage_eval", "download", "--domain", self.domain,
                    "--retriever", name, "--dry-run"]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()) as output:
                main()
            self.assertIn("chunk256_embeddings.npy", output.getvalue())
            self.assertIn("chunk256_embeddings_part2.npy", output.getvalue())
            self.assertIn("indices/dense_manifest.json", output.getvalue())

    def _lora_manifest(self, paths):
        first = paths[2]
        second = first.with_name("chunk256_embeddings_part2.npy")
        sha = retrieval.file_sha256
        path = self.root / "indices/dense_manifest.json"
        meta = {
            "checkpoint": "checkpoint-404", "adapter_tensors": 504, "row_order": "shared",
            "revision": retrieval.QWEN_REVISION, "base_model": retrieval.QWEN,
            "adapter_sha256": sha(paths[5]), "config_sha256": sha(paths[4]),
        }
        layout = {
            "base_rows": 2, "rows": 3, "chunk_index_sha256": sha(paths[0]),
            "chunk_texts_sha256": sha(paths[1]),
            "parts": {"qwen3-lora/augmented": {
                "first_sha256": sha(first), "second_sha256": sha(second),
            }},
        }
        path.write_text(json.dumps({"domains": {self.domain: layout}, "qwen3_lora": meta}))
        return path

    def test_two_dense_parts_share_one_ranking(self):
        import numpy as np

        class Fake:
            def encode(self, texts, query):
                return np.array([[1, 0]], dtype="f4")

        for name in ("qwen3", "reasonir", "qwen3-lora"):
            paths = [self.root / f for f in retrieval.paths(self.domain, name)]
            for p in paths[2:]:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            np.save(paths[2], np.array([[0, 1], [0.6, 0.8]], dtype="f4"))
            if name == "qwen3-lora":
                np.save(paths[3], np.arange(2, dtype="u4"))
            with self.assertRaises(FileNotFoundError):
                retrieval.Retriever(self.root, self.domain, name, encoder=Fake())
            tail = paths[2].with_name("chunk256_embeddings_part2.npy")
            np.save(tail, np.array([[1, 0]], dtype="f4"))
            if name == "qwen3-lora":
                self._lora_manifest(paths)
            with closing(retrieval.Retriever(self.root, self.domain, name, encoder=Fake())) as eng:
                hits = eng.search("test", 2)
                self.assertEqual([h["title"] for h in hits], ["Beta", "Alpha"])
                self.assertEqual(hits[1]["snippet"], "snippet 1")
            with self.assertRaises(ValueError):
                retrieval.Retriever(self.root, self.domain, name, encoder=Fake(), matrix=paths[2])

    def test_reject_unverified_or_mixed_lora_files(self):
        import numpy as np

        paths = [self.root / p for p in retrieval.paths(self.domain, "qwen3-lora")]
        for p in paths[2:]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        tail = paths[2].with_name("chunk256_embeddings_part2.npy")
        np.save(paths[2], np.eye(2, dtype="f4"))
        np.save(tail, np.array([[0, 1]], dtype="f4"))
        np.save(paths[3], np.arange(2, dtype="u4"))

        def load():
            return retrieval.Retriever(self.root, self.domain, "qwen3-lora", encoder=object())

        manifest = self._lora_manifest(paths)
        fresh = manifest.read_bytes()
        manifest.write_text('{"domains": {}}')
        with self.assertRaisesRegex(ValueError, "Unverified"):
            load()
        manifest.write_bytes(fresh)
        with closing(load()) as engine:
            self.assertEqual(len(engine.matrix), 2)
        for p in [paths[2], tail, paths[4], paths[5], paths[0], paths[1]]:
            with self.subTest(file=p):
                original = p.read_bytes()
                p.write_bytes(original[:-1] + b"!")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    load()
                p.write_bytes(original)
        np.save(paths[3], np.array([1, 0]))
        with self.assertRaisesRegex(ValueError, "row map"):
            load()

    def test_custom_lora_matrix_needs_no_published_vectors(self):
        import numpy as np

        paths = [self.root / p for p in retrieval.paths(self.domain, "qwen3-lora")]
        for p in paths[4:]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        custom = self.root / "custom.npy"
        np.save(custom, np.array([[1, 0], [0, 1], [0, 1]], dtype="f4"))

        class MockEncoder:
            def encode(self, texts, query):
                return np.array([[1, 0]], dtype="f4")

        with closing(retrieval.Retriever(
            self.root, self.domain, "qwen3-lora", encoder=MockEncoder(), matrix=custom
        )) as engine:
            self.assertEqual(engine.search("test", k=1)[0]["title"], "Alpha")


class ApiTests(unittest.TestCase):
    def test_empty_rewrite(self):
        class Fake:
            def chat(self, *args, **kwargs):
                return " "

        self.assertEqual(rewrite(Fake(), "keywords"), "keywords")

    def test_api_workflow(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, body))
                if self.path == "/search":
                    result = {
                        "results": [{"doc_id": "1", "title": "Candidate", "snippet": "Abstract."}]
                    }
                elif self.path == "/v1/responses":
                    result = {
                        "output": [
                            {"type": "web_search_call", "status": "completed"},
                            {
                                "type": "message",
                                "content": [
                                    {"type": "output_text", "text": '{"selected_titles":[]}'}
                                ],
                            },
                        ]
                    }
                else:
                    if body["model"] == "rewriter":
                        text = "new query"
                    elif body["messages"][0]["content"] == api.PLAN:
                        text = '{"query":"KW","intent":"the information needed"}'
                    else:
                        text = '{"selected_titles":["Candidate"]}'
                    result = {"choices": [{"message": {"content": text}}]}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:" + str(server.server_port)
        env = {
            "MODEL_NAME": "planner",
            "MODEL_BASE_URL": url + "/v1",
            "REWRITE_NAME": "rewriter",
            "REWRITE_BASE_URL": url + "/v1",
            "SEARCH_URL": url + "/search",
        }
        with patch.dict(os.environ, env, clear=True), tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "predictions.jsonl"
            args = [
                "sage_eval",
                "run",
                "--domain",
                "computer_science",
                "--task",
                "short",
                "--limit",
                "1",
                "--output",
                str(dest),
                "--retriever",
                "remote",
                "--rewrite",
            ]
            for extra in ([], ["--resume"]):
                with patch("sys.argv", args + extra), redirect_stdout(io.StringIO()):
                    main()
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[2][1]["query"], "new query")
            self.assertIn("information needed", calls[1][1]["messages"][1]["content"])
            self.assertNotIn("ground_truth", json.dumps(calls))
            self.assertNotIn("generation_plan", json.dumps(calls))
            self.assertEqual(predictions(dest), {"short/computer_science/001": ["Candidate"]})
            row = api.run_one(questions("open", "computer_science", 1)[0], api.Client(), web=True)
            self.assertEqual(row["selected_titles"], [])


if __name__ == "__main__":
    unittest.main()
