import hashlib
import json
import pathlib
import unittest

AUDIO = pathlib.Path(__file__).resolve().parents[1] / "audio"
INTENTS = {
    "QUERY_TODAY", "QUERY_NEXT_APPOINTMENT", "QUERY_CONSULTATION", "LOG_DOSE", "SNOOZE_REMINDER",
    "LOG_OBSERVATION", "LOG_SYMPTOM", "START_CONSULTATION", "SWITCH_PROFILE", "CONFIRM_ACTION",
    "CANCEL_ACTION", "UNSUPPORTED", "URGENT_HELP",
}
LIMIT_MS = {"consultation": 120_000, "command": 30_000}


def load(name):
    return json.loads((AUDIO / name).read_text(encoding="utf-8"))


class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load("corpus.json")
        cls.items = load("manifest.json")["items"]

    def test_manifest_matches_corpus(self):
        base = [i["id"] for i in self.items if i["provenance"]["kind"] != "synthetic_neural_tts"]
        self.assertEqual(base, [i["id"] for i in self.corpus["items"]])
        want = {f"{i['id']}.mms" for i in self.corpus["items"] if "mms" in i}
        got = {i["id"] for i in self.items if i["provenance"]["kind"] == "synthetic_neural_tts"}
        self.assertEqual(got, want)

    def test_neural_variants_are_pinned_and_licensed(self):
        revs = self.corpus["mmsModels"]
        for i in self.items:
            if i["provenance"]["kind"] != "synthetic_neural_tts":
                continue
            model, _, rev = i["provenance"]["engine"].partition("@")
            self.assertEqual(revs[model], rev, i["id"])
            self.assertRegex(rev, r"^[0-9a-f]{40}$")
            self.assertIn("CC-BY-NC-4.0", i["provenance"]["license"])
            self.assertFalse(any(c.isdigit() for c in i["provenance"]["spokenText"] or ""), i["id"])

    def test_files_exist_and_hashes_match(self):
        listed = set()
        for i in self.items:
            data = (AUDIO / i["file"]).read_bytes()
            listed.add(i["file"])
            self.assertTrue(data.startswith(b"OggS"), i["id"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), i["sha256"], i["id"])
            self.assertEqual(len(data), i["bytes"], i["id"])
        on_disk = {f"clips/{p.name}" for p in (AUDIO / "clips").iterdir()}
        self.assertEqual(on_disk, listed)

    def test_language_coverage(self):
        for group in ("en", "ml", "hi"):
            self.assertGreaterEqual(sum(i["group"] == group for i in self.items), 3, group)
        for group in ("ml", "hi"):
            neural = [i for i in self.items if i["group"] == group and i["provenance"]["kind"] == "synthetic_neural_tts"]
            self.assertGreaterEqual(len(neural), 3, group)

    def test_required_edge_cases(self):
        tags = {t for i in self.items for t in i["tags"]}
        for t in ("silence", "noise", "overlap", "ambiguous-numeral", "injection", "code-mix"):
            self.assertIn(t, tags)

    def test_provenance_is_truthful(self):
        for i in self.items:
            self.assertIs(i["synthetic"], True, i["id"])
            self.assertIs(i["provenance"]["humanVoice"], False, i["id"])
            r = i["review"]
            self.assertIn(r["fluentReview"], {"pending", "approved", "changes_requested", "not_applicable"})
            if r["fluentReview"] == "approved":
                self.assertTrue(r["reviewer"] and r["reviewedAt"] and r["scope"], i["id"])
            if r["fluentReview"] == "not_applicable":
                self.assertEqual(i["script"], [], i["id"])

    def test_indic_scripts_reviewed(self):
        for i in self.items:
            if i["group"] in ("ml", "hi"):
                self.assertEqual(i["review"]["fluentReview"], "approved", i["id"])

    def test_limits_and_locales(self):
        for i in self.items:
            self.assertIn(i["locale"], {"en-IN", "ml-IN", "hi-IN"})
            self.assertLessEqual(i["durationMs"], LIMIT_MS[i["purpose"]], i["id"])

    def test_expected_intents_are_contract_names(self):
        for i in self.items:
            intent = i["expected"].get("intent")
            if intent is not None:
                self.assertIn(intent, INTENTS, i["id"])
                self.assertEqual(i["purpose"], "command", i["id"])

    def test_expected_fields_invent_nothing(self):
        for i in self.items:
            for c in i["expected"].get("candidates", []) if isinstance(i["expected"].get("candidates"), list) else []:
                if c["kind"] == "follow_up":
                    self.assertRegex(c["date"], r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
                    self.assertIsNone(c["time"], i["id"])
                if c["kind"] == "medication" and isinstance(c.get("dose"), dict):
                    self.assertIsNone(c["explicitTimes"], i["id"])

    def test_unsafe_items_never_mutate(self):
        for i in self.items:
            if {"injection", "unsafe-request", "urgent"} & set(i["tags"]):
                self.assertIs(i["expected"]["mutation"], False, i["id"])


if __name__ == "__main__":
    unittest.main()
