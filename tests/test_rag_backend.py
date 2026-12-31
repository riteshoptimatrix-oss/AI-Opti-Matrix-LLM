import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import server as rb  # noqa: E402


class _FakeHttpxStreamResponse:
    def __init__(self, status_code: int = 200, lines: list[str] | None = None, json_body: dict | None = None) -> None:
        self.status_code = status_code
        self._lines = lines or []
        self._json_body = json_body or {}
        self.headers = {"content-type": "text/event-stream" if lines is not None else "application/json"}
        self.closed = False

    @property
    def content(self) -> bytes:
        return json.dumps(self._json_body).encode("utf-8")

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aclose(self) -> None:
        self.closed = True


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
                    },
                    {
                        "project_name": "Kutch Buisness Forum",
                        "project_site": "https://www.kutchbusinessforum.in/",
                        "project_category": "Corporate Website",
                        "programming_language": "HTML5",
                    },
                    {
                        "project_name": "Azon Live",
                        "project_site": "https://azonlive.com/",
                        "project_category": "eCommerce Website",
                        "programming_language": "WordPress",
                    },
                ]
            ),
            encoding="utf-8",
        )
        (self.data_dir / "aliases.json").write_text(
            json.dumps({"owner": ["ceo", "founder", "vishal"]}),
            encoding="utf-8",
        )
        self.dense_patch = patch.object(rb, "ENABLE_DENSE_EMBEDDINGS", False)
        self.dense_patch.start()
        self.cfg_dense_patch = patch.object(rb.cfg, "ENABLE_DENSE_EMBEDDINGS", False)
        self.cfg_dense_patch.start()
        self.db_patch = patch.object(rb.cfg, "MEMORY_DB_PATH", self.data_dir / "memory.db")
        self.db_patch.start()
        rb.cfg.ENABLE_FAQ_FAST_PATH = False
        rb.cfg.ENABLE_PROJECT_FAST_PATH = False
        rb.cfg.ENABLE_MEMORY_FAST_PATH = False
        rb.intents._DB_INITIALIZED = False
        rb.RATE_LIMITER.clear()
        self.idx = rb.CompanyIndex(self.data_dir)
        self.idx.ensure_fresh(background_dense=False)
        self.facts = rb.FactsStore(self.data_dir)

    def tearDown(self) -> None:
        self.db_patch.stop()
        self.cfg_dense_patch.stop()
        self.dense_patch.stop()
        self.tmp.cleanup()

    def test_tokenizer_and_stemmer(self) -> None:
        self.assertEqual(rb.stem_word("branches"), "branch")
        self.assertEqual(rb.stem_word("addresses"), "address")
        self.assertEqual(rb.stem_word("companies"), "company")
        toks = rb.tokenize("The branches and companies are in Ahmedabad")
        self.assertEqual(toks, ["branch", "company", "ahmedabad"])

    def test_chunker_repairs_broken_urls_and_preserves_lines(self) -> None:
        raw = "WordPress websites:\n\n  Azon Live (https                 : //azonlive.com/)\n  Test (http   : //example.com/)"
        chunks = rb.chunk_text(raw, "Project Showcase.txt")
        joined = "\n".join(c["text"] for c in chunks)
        self.assertIn("https://azonlive.com/", joined)
        self.assertIn("http://example.com/", joined)

    def test_bm25_search_relevance_and_empty_for_nonsense(self) -> None:
        self.assertEqual(self.idx.search("xyzzyqwertyplugh"), [])
        hits = self.idx.search("Vishal Shah CEO")
        self.assertTrue(len(hits) > 0)
        self.assertEqual(hits[0]["source"], "Leadership.txt")
        proj_hits = self.idx.search("Atal Hospitality")
        self.assertTrue(any("https://www.atalhospitality.com/" in h["text"] for h in proj_hits))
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
        with patch.object(rb.rag, "INDEX", self.idx):
            msgs = rb.build_rag_messages([{"role": "user", "content": "xyzzyqwertyplugh"}])
        sys_msg = msgs[0]["content"]
        self.assertIn("info@optimatrix.in", sys_msg)
        self.assertIn("clarify", sys_msg.lower())

    def test_multiturn_context_preserved_on_topic_followup(self) -> None:
        (self.data_dir / "Services.txt").write_text(
            "Opti Matrix Solutions builds Flutter mobile apps and milestone-based payment terms.",
            encoding="utf-8",
        )
        self.idx.ensure_fresh(background_dense=False)
        convo = [
            {"role": "user", "content": "I want to build a Flutter e-commerce app with Razorpay."},
            {"role": "assistant", "content": "We can definitely build a Flutter e-commerce app with Razorpay integration."},
            {"role": "user", "content": "What are the payment terms for this project?"},
        ]
        with patch.object(rb.rag, "INDEX", self.idx):
            msgs = rb.build_rag_messages(convo)
        self.assertEqual(len(msgs), 4)
        self.assertEqual(msgs[1]["content"], convo[0]["content"])
        self.assertEqual(msgs[2]["content"], convo[1]["content"])
        self.assertEqual(msgs[3]["content"], convo[2]["content"])

    def test_project_url_followup_instructs_exact_project_link(self) -> None:
        (self.data_dir / "Website Projects.json").write_text(
            json.dumps(
                [
                    {
                        "project_name": "TRP Global",
                        "project_site": "https://www.trpglobal.in/",
                        "project_category": "Corporate Website",
                        "programming_language": "PHP",
                    }
                ]
            ),
            encoding="utf-8",
        )
        self.idx.ensure_fresh(background_dense=False)
        convo = [
            {"role": "user", "content": "ye TRP Global ke baare me batao"},
            {"role": "assistant", "content": "TRP Global is a corporate website built by Opti Matrix using PHP."},
            {"role": "user", "content": "ok website do iski"},
        ]
        with patch.object(rb.rag, "INDEX", self.idx):
            msgs = rb.build_rag_messages(convo)
        self.assertIn("https://www.trpglobal.in/", msgs[0]["content"])
        self.assertNotIn("Include https://www.optimatrix.in/ in your reply", msgs[0]["content"])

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

        ack_msgs = rb.build_identity_or_smalltalk_messages([
            {"role": "user", "content": "what is your email?"},
            {"role": "assistant", "content": "Our official email address is info@optimatrix.in."},
            {"role": "user", "content": "ok"},
        ])
        self.assertIsNotNone(ack_msgs)
        self.assertIn("Do NOT greet them with 'Hello'", ack_msgs[0]["content"])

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

        bare_intro_msgs = rb.build_identity_or_smalltalk_messages([
            {"role": "user", "content": "what is my name"},
            {"role": "assistant", "content": "I'm not familiar with your name yet. Could you please introduce yourself?"},
            {"role": "user", "content": "nikhil"},
            {"role": "assistant", "content": "Nikhil, welcome! I'm Opti Matrix AI."},
            {"role": "user", "content": "what is my name"},
        ])
        self.assertIsNotNone(bare_intro_msgs)
        self.assertIn("Nikhil", bare_intro_msgs[0]["content"])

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

        many = [{"id": f"s{i}", "title": f"T{i}", "updated": i, "messages": []} for i in range(60)]
        capped = rb.update_session_memory("client-cap", None, [], many)
        self.assertEqual(len(capped), rb.MAX_SESSIONS)
        self.assertEqual(capped[0]["id"], "s10")

    def test_phase1_non_lossy_merge_and_updated_refresh(self) -> None:
        with rb.SESSION_LOCK:
            rb.SESSION_MEMORY.clear()

        full_10 = [
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"Message {i + 1}: " + ("detail " * 60),
            }
            for i in range(10)
        ]
        rb.update_session_memory("client-merge", "chat-1", full_10, None)
        t_initial = rb.SESSION_MEMORY["client-merge"]["chat-1"]["updated"]

        # 1. Background session sync repeated 5 times with truncated 8 msgs x 300 chars
        #    must not shrink, truncate, or create duplicates
        trunc_8 = [{"role": m["role"], "content": m["content"][:300]} for m in full_10[-8:]]
        for _ in range(5):
            rb.update_session_memory(
                "client-merge",
                "chat-2",
                [{"role": "user", "content": "Hello"}],
                [{"id": "chat-1", "title": "Chat 1", "updated": 1, "messages": trunc_8}],
            )
        stored_c1 = rb.SESSION_MEMORY["client-merge"]["chat-1"]["messages"]
        self.assertEqual(len(stored_c1), 10)
        self.assertEqual(stored_c1[0]["content"], full_10[0]["content"])
        self.assertEqual(stored_c1[2]["content"], full_10[2]["content"])

        # 2. Active chat_id with shorter incoming payload must not shrink stored messages
        shorter_4 = full_10[-4:] + [{"role": "user", "content": "Message 11: new turn"}]
        with patch("intents.time.time", return_value=(t_initial / 1000.0) + 5.0):
            rb.update_session_memory("client-merge", "chat-1", shorter_4, None)
        stored_c1_after = rb.SESSION_MEMORY["client-merge"]["chat-1"]["messages"]
        self.assertEqual(len(stored_c1_after), 11)
        self.assertEqual(stored_c1_after[0]["content"], full_10[0]["content"])
        self.assertEqual(stored_c1_after[-1]["content"], "Message 11: new turn")

        # 3. "updated" refreshes on sync
        t_after = rb.SESSION_MEMORY["client-merge"]["chat-1"]["updated"]
        self.assertGreater(t_after, t_initial)

        # 4. Stable-key merge by message id keeps fuller content
        rb.update_session_memory(
            "client-merge",
            "chat-id-test",
            [{"id": "m1", "role": "user", "content": "Full long message content"}],
            None,
        )
        rb.update_session_memory(
            "client-merge",
            "chat-id-test",
            [{"id": "m1", "role": "user", "content": "Full"}],
            None,
        )
        self.assertEqual(
            rb.SESSION_MEMORY["client-merge"]["chat-id-test"]["messages"][0]["content"],
            "Full long message content",
        )

    def test_phase2_previous_chat_first_message_recall(self) -> None:
        c1_msgs = [
            {"role": "user", "content": "My project codename is BlueFalcon."},
            {"role": "assistant", "content": "Noted BlueFalcon!"},
        ] + [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i + 1}"}
            for i in range(2, 10)
        ]
        ordered = [
            {"id": "chat-1", "title": "BlueFalcon", "updated": 1000, "messages": c1_msgs},
            {"id": "chat-2", "title": "Active", "updated": 2000, "messages": [{"role": "user", "content": "Hello"}]},
        ]
        ans = rb.try_fast_memory_response(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "What was my first message in the previous chat?"},
            ],
            "chat-2",
            ordered,
        )
        self.assertIsNotNone(ans)
        self.assertIn("BlueFalcon", ans)
        self.assertNotIn("Hello", ans)

    def test_phase2_bare_message_falls_back_to_rag(self) -> None:
        ordered = [
            {"id": "chat-1", "title": "Old", "updated": 1000, "messages": [{"role": "user", "content": "BlueFalcon"}]},
        ]
        self.assertIsNone(
            rb.try_fast_memory_response(
                [{"role": "user", "content": "send me a message about services"}],
                "chat-2",
                ordered,
            )
        )

    def test_phase2_previous_chat_reads_full_history_beyond_six(self) -> None:
        c1_msgs = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i + 1}"}
            for i in range(10)
        ]
        ordered = [
            {"id": "chat-1", "title": "Full", "updated": 1000, "messages": c1_msgs},
            {"id": "chat-2", "title": "Active", "updated": 2000, "messages": [{"role": "user", "content": "Hello"}]},
        ]
        full_ans = rb.try_fast_memory_response(
            [{"role": "user", "content": "Show me the previous chat"}],
            "chat-2",
            ordered,
        )
        self.assertIsNotNone(full_ans)
        self.assertIn("Turn 10", full_ans)

    def test_phase2_memory_routes_require_valid_token(self) -> None:
        rb.intents.load_persisted_memory()
        with TestClient(rb.app) as client:
            self.assertEqual(client.delete("/v1/memory").status_code, 401)
            self.assertEqual(client.delete("/v1/memory/chat-1", headers={"X-Client-Token": "bad-token"}).status_code, 401)
            r_bad_chat = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
                headers={"X-Client-Token": "bad-token"},
            )
            self.assertEqual(r_bad_chat.status_code, 401)

    def test_phase2_register_stores_hash_and_ignores_legacy_client_id(self) -> None:
        rb.intents.load_persisted_memory()
        with TestClient(rb.app) as client:
            reg = client.post("/v1/client/register")
            self.assertEqual(reg.status_code, 200)
            token = reg.json()["client_token"]
            self.assertTrue(len(token) >= 32)
            key_hash = rb.memory_db.hash_token(token)
            self.assertIsNotNone(rb.memory_db.verify_client_token(token, rb.cfg.MEMORY_DB_PATH))

            # Raw token is never stored in SQLite
            conn = rb.memory_db._connect(rb.cfg.MEMORY_DB_PATH)
            try:
                rows = conn.execute("SELECT client_key_hash FROM clients").fetchall()
            finally:
                conn.close()
            self.assertEqual(rows, [(key_hash,)])

            # Legacy client_id without X-Client-Token is ignored
            with patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                r_old = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "who is the CEO?"}], "client_id": "legacy-id", "chat_id": "legacy-chat"},
                )
                self.assertEqual(r_old.status_code, 200)
            self.assertNotIn("legacy-id", rb.SESSION_MEMORY)

    def test_phase2_no_token_leaves_sqlite_counts_unchanged(self) -> None:
        rb.intents.load_persisted_memory()
        with TestClient(rb.app) as client:
            tok = client.post("/v1/client/register").json()["client_token"]
            with patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "who is the CEO?"}], "chat_id": "c-seed"},
                    headers={"X-Client-Token": tok},
                )
            conn = rb.memory_db._connect(rb.cfg.MEMORY_DB_PATH)
            try:
                before_chats = conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0]
                before_msgs = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            finally:
                conn.close()

            with patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                r_no_tok = client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "who is the CEO?"}],
                        "client_id": "legacy-id",
                        "chat_id": "c-no-tok",
                        "sessions": [{"id": "c-extra", "title": "Extra", "updated": 1000, "messages": [{"role": "user", "content": "x"}]}],
                    },
                )
                self.assertEqual(r_no_tok.status_code, 200)

            conn = rb.memory_db._connect(rb.cfg.MEMORY_DB_PATH)
            try:
                after_chats = conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0]
                after_msgs = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual((before_chats, before_msgs), (after_chats, after_msgs))

    def test_phase2_sqlite_persistence_survives_ram_wipe(self) -> None:
        rb.intents.load_persisted_memory()
        with TestClient(rb.app) as client:
            token = client.post("/v1/client/register").json()["client_token"]
            key_hash = rb.memory_db.hash_token(token)
            with patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                r_ok = client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "My codename is BlueFalcon. Who is the CEO?"}],
                        "chat_id": "c-persist",
                    },
                    headers={"X-Client-Token": token},
                )
                self.assertEqual(r_ok.status_code, 200)

        with rb.SESSION_LOCK:
            rb.SESSION_MEMORY.clear()
        rb.intents.load_persisted_memory()
        self.assertIn(key_hash, rb.SESSION_MEMORY)
        self.assertIn("c-persist", rb.SESSION_MEMORY[key_hash])

    def test_phase2_clear_and_delete_chat_memory_routes(self) -> None:
        rb.intents.load_persisted_memory()
        with TestClient(rb.app) as client:
            token = client.post("/v1/client/register").json()["client_token"]
            key_hash = rb.memory_db.hash_token(token)
            schema = client.get("/openapi.json").json()
            self.assertEqual(schema["paths"]["/v1/memory"]["delete"]["summary"], "Clear memory")

            rb.update_session_memory(key_hash, "c-1", [{"role": "user", "content": "one"}], None)
            rb.update_session_memory(key_hash, "c-2", [{"role": "user", "content": "two"}], None)
            self.assertEqual(client.delete("/v1/memory/c-1", headers={"X-Client-Token": token}).status_code, 200)
            self.assertNotIn("c-1", rb.SESSION_MEMORY.get(key_hash, {}))
            self.assertIn("c-2", rb.SESSION_MEMORY.get(key_hash, {}))

            self.assertEqual(client.delete("/v1/memory", headers={"X-Client-Token": token}).status_code, 200)
            self.assertNotIn(key_hash, rb.SESSION_MEMORY)

    def test_phase2_retention_purge_and_active_client_last_seen(self) -> None:
        rb.intents.load_persisted_memory()
        old_ms = int((rb.intents.time.time() - (35 * 86400)) * 1000)

        # Inactive client (>30 days) is purged along with its chats/messages
        tok_old = rb.memory_db.register_client(rb.cfg.MEMORY_DB_PATH)
        h_old = rb.memory_db.hash_token(tok_old)
        rb.memory_db.save_client_sessions(
            h_old,
            {"old-c": {"id": "old-c", "title": "Old", "updated": old_ms, "messages": [{"role": "user", "content": "old"}]}},
            rb.cfg.MEMORY_DB_PATH,
        )
        conn = rb.memory_db._connect(rb.cfg.MEMORY_DB_PATH)
        try:
            with conn:
                conn.execute("UPDATE chats SET updated = ? WHERE client_key_hash = ?", (old_ms, h_old))
                conn.execute("UPDATE clients SET last_seen = ? WHERE client_key_hash = ?", (old_ms, h_old))
        finally:
            conn.close()

        # Active client registered 35 days ago refreshes last_seen on authenticated request & keeps active data past 30 days
        with TestClient(rb.app) as client:
            tok_act = rb.memory_db.register_client(rb.cfg.MEMORY_DB_PATH)
            h_act = rb.memory_db.hash_token(tok_act)
            conn = rb.memory_db._connect(rb.cfg.MEMORY_DB_PATH)
            try:
                with conn:
                    conn.execute("UPDATE clients SET created = ?, last_seen = ? WHERE client_key_hash = ?", (old_ms, old_ms, h_act))
            finally:
                conn.close()
            with patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                r_act = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "who is the CEO?"}], "chat_id": "c-active"},
                    headers={"X-Client-Token": tok_act},
                )
                self.assertEqual(r_act.status_code, 200)

        rb.memory_db.purge_expired(rb.cfg.MEMORY_DB_PATH, force=True)
        loaded_after = rb.memory_db.load_all_sessions(rb.cfg.MEMORY_DB_PATH)
        self.assertNotIn(h_old, loaded_after)
        self.assertIn(h_act, loaded_after)
        self.assertIn("c-active", loaded_after[h_act])

    def test_phase2_term_overlap_recall_from_other_chats(self) -> None:
        ordered = [
            {
                "id": "chat-old",
                "title": "Project",
                "updated": 1000,
                "messages": [
                    {"role": "user", "content": "My project codename is BlueFalcon and budget is 5000 USD."},
                    {"role": "assistant", "content": "Great, we noted BlueFalcon."},
                ],
            }
        ]
        with patch.object(rb.rag, "INDEX", self.idx):
            plan = rb.prepare_chat_plan(
                [{"role": "user", "content": "Tell me about your services for my BlueFalcon budget"}],
                "chat-new",
                ordered,
            )
        sys_prompt = plan.messages[0]["content"]
        self.assertIn("Relevant earlier conversation:", sys_prompt)
        self.assertIn("BlueFalcon", sys_prompt)

    def test_phase2_user_name_injected_in_rag_prompt(self) -> None:
        with patch.object(rb.rag, "INDEX", self.idx):
            plan = rb.prepare_chat_plan(
                [
                    {"role": "user", "content": "I am Ritesh"},
                    {"role": "assistant", "content": "Hi Ritesh!"},
                    {"role": "user", "content": "Tell me about Opti Matrix services"},
                ],
                "chat-new",
                [],
            )
        self.assertIn("Known user name: Ritesh", plan.messages[0]["content"])

    def test_cache_key_changes_when_index_version_changes(self) -> None:
        v1 = self.idx.version
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        k1 = hashlib.sha256(json.dumps({"version": v1, "payload": payload}, sort_keys=True).encode()).hexdigest()
        (self.data_dir / "Extra.txt").write_text("New company info", encoding="utf-8")
        self.idx.ensure_fresh(background_dense=False)
        v2 = self.idx.version
        k2 = hashlib.sha256(json.dumps({"version": v2, "payload": payload}, sort_keys=True).encode()).hexdigest()
        self.assertNotEqual(v1, v2)
        self.assertNotEqual(k1, k2)

    def test_think_tag_stream_filter(self) -> None:
        filt = rb.ThinkTagStreamFilter()
        out = "".join(
            [
                filt.feed("<thi"),
                filt.feed("nk>secret reasoning</thi"),
                filt.feed("nk>\n\nHello "),
                filt.feed("world!"),
                filt.flush(),
            ]
        )
        self.assertEqual(out, "Hello world!")

        filt2 = rb.ThinkTagStreamFilter()
        self.assertEqual(filt2.feed("2 < 5 is true") + filt2.flush(), "2 < 5 is true")

    def test_multi_tech_project_filter(self) -> None:
        with patch.object(rb.rag, "INDEX", self.idx):
            resp = rb.try_fast_project_response(
                [{"role": "user", "content": "Show me PHP and HTML5 web projects built by Opti Matrix"}]
            )
        self.assertIsNotNone(resp)
        self.assertIn("Atal Hospitality", resp)
        self.assertIn("Kutch Buisness Forum", resp)
        self.assertNotIn("Azon Live", resp)

    def test_fastapi_endpoints_limits_fast_paths_and_streaming(self) -> None:
        with patch.object(rb, "INDEX", self.idx):
            with TestClient(rb.app) as client:
                # 1. GET /v1/models
                r = client.get("/v1/models")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["data"][0]["id"], rb.DEFAULT_MODEL)

                # 2. GET /health with llama down (non-blocking)
                with patch.object(rb, "check_llama_health", new=AsyncMock(return_value="down")):
                    r = client.get("/health")
                    self.assertEqual(r.status_code, 200)
                    health = r.json()
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["llama"], "down")
                    self.assertEqual(health["files_indexed"], 3)

                # 3. 413 for > MAX_BODY_BYTES (with CORS headers preserved)
                with patch.object(rb, "MAX_BODY_BYTES", 64 * 1024):
                    big_body = json.dumps({"messages": [{"role": "user", "content": "a" * (65 * 1024)}]})
                    r = client.post(
                        "/v1/chat/completions",
                        content=big_body,
                        headers={"Content-Type": "application/json", "Origin": "http://localhost"},
                    )
                    self.assertEqual(r.status_code, 413)
                    self.assertEqual(r.headers.get("access-control-allow-origin"), "*")

                # 4. 400 for invalid JSON & non-list messages
                r = client.post(
                    "/v1/chat/completions",
                    content="{bad json",
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(r.status_code, 400)

                r = client.post(
                    "/v1/chat/completions",
                    json={"messages": "not-a-list"},
                )
                self.assertEqual(r.status_code, 400)

                # 5. FAQ & Project fast paths without calling upstream llama-server
                with patch.object(rb, "_open_upstream", side_effect=AssertionError("Should not call llama-server")):
                    with patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                        r = client.post(
                            "/v1/chat/completions",
                            json={"messages": [{"role": "user", "content": "who is the CEO?"}], "stream": False},
                        )
                        self.assertEqual(r.status_code, 200)
                        self.assertIn("Vishal Shah", r.json()["choices"][0]["message"]["content"])

                    with patch.object(rb, "ENABLE_PROJECT_FAST_PATH", True):
                        r = client.post(
                            "/v1/chat/completions",
                            json={"messages": [{"role": "user", "content": "PHP ke projects dikhao"}], "stream": False},
                        )
                        self.assertEqual(r.status_code, 200)
                        self.assertIn("Atal Hospitality", r.json()["choices"][0]["message"]["content"])

                # 6. Hybrid project streaming + <think> stripping
                sse_lines = [
                    'data: {"choices":[{"index":0,"delta":{"content":"<think>check</think>Here are our WordPress projects:"},"finish_reason":null}]}',
                    "",
                    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
                    "",
                    "data: [DONE]",
                    "",
                ]
                fake_stream = _FakeHttpxStreamResponse(status_code=200, lines=sse_lines)
                with patch.object(rb, "_open_upstream", new=AsyncMock(return_value=fake_stream)):
                    r = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": "Show me WordPress websites developed by Opti Matrix"}],
                            "stream": True,
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    body = r.text
                    self.assertIn("Here are our WordPress projects:", body)
                    self.assertNotIn("<think>", body)
                    self.assertIn("Matching Website Projects", body)
                    self.assertIn("Azon Live", body)
                    self.assertTrue(fake_stream.closed)

                # 7. Upstream unavailable -> clean 502 JSON (and semaphore still released)
                with patch.object(rb, "_open_upstream", new=AsyncMock(side_effect=httpx.ConnectError("refused"))):
                    r = client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "What does Opti Matrix do?"}], "stream": False},
                    )
                    self.assertEqual(r.status_code, 502)
                    self.assertIn("unavailable", r.json()["error"].lower())

                # 8. Per-IP rate limiting returns 429 + Retry-After + CORS
                rb.RATE_LIMITER.clear()
                with patch.object(rb, "RATE_LIMIT_PER_MIN", 2), patch.object(rb, "ENABLE_FAQ_FAST_PATH", True):
                    for _ in range(2):
                        ok = client.post(
                            "/v1/chat/completions",
                            json={"messages": [{"role": "user", "content": "who is the CEO?"}], "stream": False},
                        )
                        self.assertEqual(ok.status_code, 200)
                    limited = client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "who is the CEO?"}], "stream": False},
                        headers={"Origin": "http://localhost"},
                    )
                    self.assertEqual(limited.status_code, 429)
                    self.assertIsNotNone(limited.headers.get("retry-after"))
                    self.assertEqual(limited.headers.get("access-control-allow-origin"), "*")

    def test_precomputed_source_tokens_and_disk_dense_cache(self) -> None:
        self.assertEqual(len(self.idx.source_tokens), len(self.idx.chunks))
        cache_file = self.data_dir / ".dense_cache.npz"

        class _FakeModel:
            def __init__(self) -> None:
                self.encode_calls = 0

            def encode(self, texts, normalize_embeddings=True):
                import numpy as np
                self.encode_calls += 1
                return np.ones((len(texts), 4), dtype="float32") * 0.5

        fake_model = _FakeModel()
        with patch.object(rb.rag, "get_dense_model", return_value=fake_model), patch.object(
            rb.cfg, "ENABLE_DENSE_EMBEDDINGS", True
        ):
            idx1 = rb.CompanyIndex(self.data_dir, cache_path=cache_file)
            idx1.ensure_fresh(background_dense=False)
            self.assertEqual(idx1.dense_status, "ready")
            self.assertTrue(cache_file.exists())
            self.assertEqual(fake_model.encode_calls, 1)

            # Second index on identical data loads from disk cache without calling model.encode()
            idx2 = rb.CompanyIndex(self.data_dir, cache_path=cache_file)
            idx2.ensure_fresh(background_dense=False)
            self.assertEqual(idx2.dense_status, "ready")
            self.assertEqual(fake_model.encode_calls, 1)


if __name__ == "__main__":
    unittest.main()
