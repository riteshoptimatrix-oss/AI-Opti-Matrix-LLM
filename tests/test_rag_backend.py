import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import server as rb  # noqa: E402


class Task1Tests(unittest.TestCase):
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
        self.idx = rb.CompanyIndex(self.data_dir)
        self.idx.ensure_fresh()

    def tearDown(self) -> None:
        self.tmp.cleanup()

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

    def test_search_returns_empty_for_nonsense(self) -> None:
        self.assertEqual(self.idx.search("xyzzyqwertyplugh"), [])
        hits = self.idx.search("Vishal Shah CEO")
        self.assertTrue(len(hits) > 0)

    def test_no_context_branch_instructs_official_email(self) -> None:
        with patch.object(rb, "INDEX", self.idx):
            msgs = rb.build_rag_messages([{"role": "user", "content": "xyzzyqwertyplugh"}])
        sys_msg = msgs[0]["content"]
        self.assertIn("info@optimatrix.in", sys_msg)
        self.assertIn("does not", sys_msg.lower().replace("do not", "does not"))

    def test_session_memory_isolation_by_client_id(self) -> None:
        with rb.SESSION_LOCK:
            rb.SESSION_MEMORY.clear()
        s_a = [{"id": "c1", "title": "Secret A", "updated": 1000, "messages": [{"role": "user", "content": "Alpha"}]}]
        s_b = [{"id": "c2", "title": "Secret B", "updated": 2000, "messages": [{"role": "user", "content": "Beta"}]}]
        ord_a = rb.update_session_memory("client-a", "c1", [{"role": "user", "content": "Alpha"}], s_a)
        ord_b = rb.update_session_memory("client-b", "c2", [{"role": "user", "content": "Beta"}], s_b)
        self.assertEqual([s["title"] for s in ord_a], ["Secret A"])
        self.assertEqual([s["title"] for s in ord_b], ["Secret B"])
        # No client_id -> no cross-session listing
        self.assertEqual(rb.update_session_memory(None, "c1", [{"role": "user", "content": "x"}], s_a), [])

    def test_http_limits_and_faq_without_upstream(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), rb.RagHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 413 for > 64KB
            big_body = json.dumps({"messages": [{"role": "user", "content": "a" * (65 * 1024)}]}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=big_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 413)

            # 400 for invalid JSON
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=b"{bad json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx2:
                urllib.request.urlopen(req2, timeout=5)
            self.assertEqual(ctx2.exception.code, 400)

            # FAQ fast path without calling urlopen
            import http.client
            faq_body = json.dumps({"messages": [{"role": "user", "content": "who is the CEO?"}], "stream": False})
            with patch("urllib.request.urlopen", side_effect=AssertionError("Should not call llama-server")):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("POST", "/v1/chat/completions", body=faq_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("Vishal Shah", data["choices"][0]["message"]["content"])
                conn.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
