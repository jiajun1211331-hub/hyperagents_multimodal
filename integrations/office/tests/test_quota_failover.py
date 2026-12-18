import json
from pathlib import Path
import tempfile
import unittest

from integrations.office.quota_failover import BACKUP_BASE, BACKUP_MODEL, QuotaRouter


class ApiError(Exception):
    status_code = 429


class QuotaFailoverTest(unittest.TestCase):
    def test_only_quota_exhaustion_switches_and_switch_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "archive.jsonl").write_text('{"archive":[1,2,3,4]}\n')
            secret = run / "mock-key"
            secret.write_text("sk-tp-test-only")
            secret.chmod(0o600)
            primary = "https://primary.invalid/v1"
            model = "openai/deepseek-v4.1-flash"
            outcomes = [ApiError("Requests rate limit exceeded"), "primary-ok",
                        ApiError("insufficient_quota: Your token-plan quota has been exhausted."),
                        "backup-ok", "sticky-ok", "restart-ok"]
            calls = []

            def call(**kwargs):
                calls.append((kwargs["api_base"], kwargs["model"], kwargs["api_key"]))
                outcome = outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

            def request(router):
                return router.completion(api_base=primary, model=model, api_key="primary-mock")

            router = QuotaRouter(call, primary, model, secret, run)
            with self.assertRaises(ApiError):
                request(router)
            self.assertFalse(router.route_file.exists())
            self.assertEqual(request(router), "primary-ok")
            self.assertEqual(router.local.provider, "aliyun")
            self.assertEqual(request(router), "backup-ok")
            self.assertEqual(router.local.provider, "tencent")
            self.assertEqual(request(router), "sticky-ok")
            router = QuotaRouter(call, primary, model, secret, run)
            self.assertEqual(request(router), "restart-ok")
            self.assertEqual(calls[:3], [(primary, model, "primary-mock")] * 3)
            self.assertEqual(calls[3:], [(BACKUP_BASE, f"openai/{BACKUP_MODEL}", "sk-tp-test-only")] * 3)
            record = router.route_file.read_text()
            self.assertNotIn("sk-tp-test-only", record)
            self.assertNotIn("primary-mock", record)
            self.assertEqual(json.loads(record)["first_uncommitted_generation"], 5)


if __name__ == "__main__":
    unittest.main()
