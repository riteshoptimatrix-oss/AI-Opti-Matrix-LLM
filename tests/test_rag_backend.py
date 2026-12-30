import hashlib
import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import server as rb  # noqa: E402


class RagBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        (self.data_dir / "Leadership.txt").write_text(
            "Vishal Shah is the Founder & CEO of Opti Matrix Solutions.",
            encoding="utf-8",
        )
        (self.data_dir / "Contact Details.txt").write_text(
            "Official general email address of Opti Matrix is info@optimatrix.in.\n"
            "Head Office (Ahmedabad): 706, Indraprastha Corporate, Prahlad Nagar, Ahmedabad.",
            encoding="utf-8",
        )
        (self.data_dir / "Website Projects.json").write_text(
            json.dumps(
                [
                    {
                        "project_name": "Atal Hospitality",
                        "project_site": "https://www.atalhospitality.com/",
                        "project_category": "Travel and Tourism",
                        "programming_language": "PHP",
                    }
                ]
            ),
            encoding="utf-8",
        )
        (self.data_dir / "aliases.json").write_text(
            json.dumps({"owner": ["ceo", "founder", "vishal"]}),
            encoding="utf-8",
        )
        self.idx = rb.CompanyIndex(self.data_dir)
        self.idx.ensure_fresh()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_tokenizer_and_stemmer(self) -> None:
        self.assertEqual(rb.stem_word("branches"), "branch")
        self.assertEqual(rb.stem_word("addresses"), "address")
        self.assertEqual(rb.stem_word("companies"), "company")
        toks = rb.tokenize("The branches and companies are in Ahmedabad")
        self.assertEqual(toks, ["branch", "company", "ahmedabad"])

    def test_bm25_search_relevance_and_empty_for_nonsense(self) -> None:
        self.assertEqual(self.idx.search("xyzzyqwertyplugh"), [])
        hits = self.idx.search("Vishal Shah CEO")
        self.assertTrue(len(hits) > 0)
        self.assertEqual(hits[0]["source"], "Leadership.txt")
        # JSON project is indexed as a single self-contained chunk
        proj_hits = self.idx.search("Atal Hospitality")
        self.assertTrue(any("https://www.atalhospitality.com/" in h["text"] for h in proj_hits))
        # Aliases from aliases.json work
        alias_hits = self.idx.search("owner")
        self.assertTrue(any(h["source"] == "Leadership.txt" for h in alias_hits))

    def test_word_boundary_prevents_substring_false_positives(self) -> None:
        self.assertFalse(rb.has_any_word("three happy usage", ("hr", "app", "usa")))
        self.assertTrue(rb.has_any_word("south africa branch", ("south africa",)))
        self.assertTrue(rb.has_any_word("contact HR team", ("hr",)))

    def test_hinglish_leaves_english_sentences_unchanged(self) -> None:
        for sentence in (
            "What do you do?",
            "What is the charge for this?",
            "What are your fees?",
            "Can you describe the mobile app?",
        ):
            self.assertEqual(rb.normalize_hinglish(sentence), sentence)

    def test_no_context_branch_instructs_official_email(self) -> None:
        with patch.object(rb, "INDEX", self.idx):
            msgs = rb.build_rag_messages([{"role": "user", "content": "xyzzyqwertyplugh"}])
        sys_msg = msgs[0]["content"]
        self.assertIn("info@optimatrix.in", sys_msg)
        self.assertIn("clarify", sys_msg.lower())

    def test_multiturn_context_preserved_on_topic_followup(self) -> None:
        (self.data_dir / "Services.txt").write_text(
            "Opti Matrix Solutions builds Flutter mobile apps and milestone-based payment terms.",
            encoding="utf-8",
        )
        self.idx.ensure_fresh()
        convo = [
            {"role": "user", "content": "I want to build a Flutter e-commerce app with Razorpay."},
            {"role": "assistant", "content": "We can definitely build a Flutter e-commerce app with Razorpay integration."},
            {"role": "user", "content": "What are the payment terms for this project?"},
        ]
        with patch.object(rb, "INDEX", self.idx):
            msgs = rb.build_rag_messages(convo)
        # System prompt + all 3 conversation turns must be preserved
        self.assertEqual(len(msgs), 4)
        self.assertEqual(msgs[1]["content"], convo[0]["content"])
        self.assertEqual(msgs[2]["content"], convo[1]["content"])
        self.assertEqual(msgs[3]["content"], convo[2]["content"])

    def test_identity_handles_bot_name_typos(self) -> None:
        for q in ("what is you name", "what is your name", "whats ur name", "who r u"):
            msgs = rb.build_identity_or_smalltalk_messages([{"role": "user", "content": q}])
            self.assertIsNotNone(msgs, f"Expected identity prompt for {q!r}")
            self.assertIn("Opti Matrix AI", msgs[0]["content"])
            self.assertNotIn("Vishal Shah", msgs[0]["content"])

        for q in ("you vishal shah ?", "are you vishal shah?", "are you the ceo?"):
            msgs = rb.build_identity_or_smalltalk_messages([{"role": "user", "content": q}])
            self.assertIsNotNone(msgs, f"Expected CEO clarification prompt for {q!r}")
            self.assertIn("No, I am Opti Matrix AI", msgs[0]["content"])

    def test_user_name_not_leaked_across_sessions_and_prompts_stay_clean(self) -> None:
        old_sessions = [{"id": "old1", "title": "Old", "updated": 1, "messages": [{"role": "user", "content": "I am Nikhil"}]}]
        self.assertEqual(rb._extract_user_name([{"role": "user", "content": "What is my name"}], old_sessions), "")

        unknown_msgs = rb.build_identity_or_smalltalk_messages([{"role": "user", "content": "who am i?"}])
        self.assertIsNotNone(unknown_msgs)
        self.assertEqual(unknown_msgs[1]["content"], "who am i?")
        self.assertIn("unknown", unknown_msgs[0]["content"].lower())

        known_msgs = rb.build_identity_or_smalltalk_messages([
            {"role": "user", "content": "I am Ritesh"},
            {"role": "assistant", "content": "Nice to meet you, Ritesh!"},
            {"role": "user", "content": "what is my name"},
        ])
        self.assertIsNotNone(known_msgs)
        self.assertEqual(known_msgs[1]["content"], "what is my name")
        self.assertIn("Ritesh", known_msgs[0]["content"])

    def test_session_memory_isolation_and_caps(self) -> None:
        with rb.SESSION_LOCK:
            rb.SESSION_MEMORY.clear()
        s_a = [{"id": "c1", "title": "Secret A", "updated": 1000, "messages": [{"role": "user", "content": "Alpha"}]}]
        s_b = [{"id": "c2", "title": "Secret B", "updated": 2000, "messages": [{"role": "user", "content": "Beta"}]}]
        ord_a = rb.update_session_memory("client-a", "c1", [{"role": "user", "content": "Alpha"}], s_a)
        ord_b = rb.update_session_memory("client-b", "c2", [{"role": "user", "content": "Beta"}], s_b)
        self.assertEqual([s["title"] for s in ord_a], ["Secret A"])
        self.assertEqual([s["title"] for s in ord_b], ["Secret B"])
        self.assertEqual(rb.update_session_memory(None, "c1", [{"role": "user", "content": "x"}], s_a), [])

        # Verify 50-session cap
        many = [{"id": f"s{i}", "title": f"T{i}", "updated": i, "messages": []} for i in range(60)]
        capped = rb.update_session_memory("client-cap", None, [], many)
        self.assertEqual(len(capped), rb.MAX_SESSIONS)
        self.assertEqual(capped[0]["id"], "s10")

    def test_cache_key_changes_when_index_version_changes(self) -> None:
        v1 = self.idx.version
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        k1 = hashlib.sha256(json.dumps({"version": v1, "payload": payload}, sort_keys=True).encode()).hexdigest()
        (self.data_dir / "Extra.txt").write_text("New company info", encoding="utf-8")
        self.idx.ensure_fresh()
        v2 = self.idx.version
        k2 = hashlib.sha256(json.dumps({"version": v2, "payload": payload}, sort_keys=True).encode()).hexdigest()
        self.assertNotEqual(v1, v2)
        self.assertNotEqual(k1, k2)

    def test_http_endpoints_limits_and_fast_paths_without_upstream(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), rb.RagHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1. GET /v1/models
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/models")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            models_data = json.loads(r.read().decode("utf-8"))
            self.assertEqual(models_data["data"][0]["id"], rb.DEFAULT_MODEL)
            conn.close()

            # 2. GET /health with llama down
            with patch("urllib.request.urlopen", side_effect=OSError("down")):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/health")
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health["llama"], "down")
                conn.close()

            # 3. 413 for > MAX_BODY_BYTES
            with patch.object(rb, "MAX_BODY_BYTES", 64 * 1024):
                big_body = json.dumps({"messages": [{"role": "user", "content": "a" * (65 * 1024)}]})
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("POST", "/v1/chat/completions", body=big_body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                r.read()
                self.assertEqual(r.status, 413)
                conn.close()

            # 4. 400 for invalid JSON & non-list messages
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/v1/chat/completions", body="{bad json", headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 400)
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/v1/chat/completions", body=json.dumps({"messages": "not-a-list"}), headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 400)
            conn.close()

            # 5. FAQ (when ENABLE_FAQ_FAST_PATH=True) & Project fast paths without calling llama-server
            with patch("urllib.request.urlopen", side_effect=AssertionError("Should not call llama-server")):
                with patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps({"messages": [{"role": "user", "content": "who is the CEO?"}], "stream": False}),
                        headers={"Content-Type": "application/json"},
                    )
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertIn("Vishal Shah", data["choices"][0]["message"]["content"])
                    conn.close()

                with patch.object(rb, "ENABLE_PROJECT_FAST_PATH", True):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps({"messages": [{"role": "user", "content": "PHP ke projects dikhao"}], "stream": False}),
                        headers={"Content-Type": "application/json"},
                    )
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertIn("Atal Hospitality", data["choices"][0]["message"]["content"])
                    conn.close()

            # 6. Hybrid project streaming (LLM intro + verified project list suffix, no fast-path bypass)
            sse_mock = (
                b'data: {"choices":[{"index":0,"delta":{"content":"Here are our WordPress projects:"},"finish_reason":null}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            )

            class _FakeResp:
                status = 200
                headers = {"Content-Type": "text/event-stream"}

                def __init__(self, raw: bytes) -> None:
                    self._lines = raw.splitlines(keepends=True)
                    self._i = 0

                def readline(self) -> bytes:
                    if self._i >= len(self._lines):
                        return b""
                    line = self._lines[self._i]
                    self._i += 1
                    return line

                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            with patch("urllib.request.urlopen", return_value=_FakeResp(sse_mock)):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"messages": [{"role": "user", "content": "Show me WordPress websites developed by Opti Matrix"}], "stream": True}),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                stream_body = r.read().decode("utf-8")
                self.assertIn("Here are our WordPress projects:", stream_body)
                self.assertIn("Matching Website Projects", stream_body)
                conn.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
