#!/usr/bin/env python3
"""Unit tests for Nest-LLM's built-in runtime self-awareness system prompt."""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve import self_aware  # noqa: E402
from serve.self_aware import inject_local_system_prompt as _inject_local_system_prompt  # noqa: E402


class _FakeEngine:
    def __init__(self, *, mock_flag=False):
        self.mock = mock_flag
        self.max_context = 262144
        self.batch = 4
        self.model_path = r"C:\models\Mistral-5-Nano-Zipf3-EXL3-2750G.basalt"


class MockEngine(_FakeEngine):
    def __init__(self):
        super().__init__(mock_flag=True)


class _FakeService:
    def __init__(self, engine=None):
        self.model = "ouroboros-nemochonk-95b-zipf3-v2"
        self.engine = engine or _FakeEngine()
        self.vision = object()
        self.card = {"kv": "fp8", "slots": 4, "video": False}
        self.gpu_indices = [0]
        self.gpu_index = 0
        self.api_base_url = "http://127.0.0.1:8080"
        self.control_base_url = "http://127.0.0.1:8080"
        self.api_key = ""

    def video_on(self):
        return False


class SelfAwarePromptTest(unittest.TestCase):
    def setUp(self):
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "NEST_SELF_AWARE",
                "BASALT_SELF_AWARE",
                "NEST_SYSTEM_PROMPT",
                "NEST_SYSTEM_PROMPT_FILE",
                "BASALT_SYSTEM_PROMPT",
                "BASALT_SYSTEM_PROMPT_FILE",
            )
        }
        for k in self._env_backup:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_on_real_engine_off_mock_engine(self):
        real_svc = _FakeService(_FakeEngine())
        mock_svc = _FakeService(MockEngine())
        self.assertTrue(self_aware.self_aware_enabled(real_svc))
        self.assertFalse(self_aware.self_aware_enabled(mock_svc))
        self.assertEqual(self_aware.build_local_system_prompt(mock_svc), "")

        os.environ["NEST_SELF_AWARE"] = "0"
        self.assertFalse(self_aware.self_aware_enabled(real_svc))
        self.assertEqual(self_aware.build_local_system_prompt(real_svc), "")

        os.environ["NEST_SELF_AWARE"] = "1"
        self.assertTrue(self_aware.self_aware_enabled(mock_svc))

    def test_windows_and_linux_gpu_yield_instructions(self):
        svc = _FakeService()
        with (
            mock.patch.object(self_aware, "_os_description", return_value="Windows 11"),
            mock.patch.object(self_aware, "_gpu_description", return_value="NVIDIA GeForce RTX 5080 (16.0 GiB VRAM)"),
            mock.patch.object(self_aware, "_ram_description", return_value="62 GiB RAM"),
            mock.patch.object(self_aware.engine_suspend, "available", return_value=False),
        ):
            win_text = self_aware.build_local_system_prompt(svc)
            self.assertIn("[Nest-LLM Local Runtime]", win_text)
            self.assertIn("ouroboros-nemochonk-95b-zipf3-v2", win_text)
            self.assertIn("Mistral-5-Nano-Zipf3-EXL3-2750G.basalt", win_text)
            self.assertIn("NVIDIA GeForce RTX 5080 (16.0 GiB VRAM)", win_text)
            self.assertIn("62 GiB RAM", win_text)
            self.assertIn("262,144", win_text)
            self.assertIn("POST http://127.0.0.1:8080/v1/unload", win_text)
            self.assertIn("auto-reloads next turn", win_text)
            self.assertIn("POST http://127.0.0.1:8080/v1/vram", win_text)
            self.assertIn("NEVER kill the Nest-LLM server process", win_text)
            self.assertNotIn("POST http://127.0.0.1:8080/sleep", win_text)
            # Byte-identical on repeat calls (KV prefix cache safe!)
            self.assertEqual(win_text, self_aware.build_local_system_prompt(svc))

        with (
            mock.patch.object(self_aware, "_os_description", return_value="Linux"),
            mock.patch.object(self_aware, "_gpu_description", return_value="NVIDIA GeForce RTX 5080 (16.0 GiB VRAM)"),
            mock.patch.object(self_aware, "_ram_description", return_value="64 GiB RAM"),
            mock.patch.object(self_aware.engine_suspend, "available", return_value=True),
        ):
            lin_text = self_aware.build_local_system_prompt(svc)
            self.assertIn("POST http://127.0.0.1:8080/sleep", lin_text)
            self.assertIn("POST http://127.0.0.1:8080/wake", lin_text)
            self.assertIn("POST http://127.0.0.1:8080/v1/unload", lin_text)

    def test_never_leaks_api_key(self):
        svc = _FakeService()
        svc.api_key = "super-secret-token-xyz-987"
        text = self_aware.build_local_system_prompt(svc)
        self.assertNotIn("super-secret-token-xyz-987", text)
        self.assertIn("Authorization: Bearer <API_KEY>", text)

    def test_idempotent_injection_and_no_caller_mutation(self):
        svc = _FakeService()
        orig = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "hi"}]
        snapshot = [dict(m) for m in orig]
        injected = _inject_local_system_prompt(orig, svc)
        self.assertEqual(orig, snapshot)
        self.assertIn("[Nest-LLM Local Runtime]", injected[0]["content"])
        self.assertIn("Be concise.", injected[0]["content"])
        # Second injection must be a no-op
        again = _inject_local_system_prompt(injected, svc)
        self.assertEqual(again, injected)

        # User-only messages get a leading system message
        user_only = [{"role": "user", "content": "who are you?"}]
        injected2 = _inject_local_system_prompt(user_only, svc)
        self.assertEqual(len(injected2), 2)
        self.assertEqual(injected2[0]["role"], "system")
        self.assertIn("[Nest-LLM Local Runtime]", injected2[0]["content"])

    def test_custom_prompt_and_placeholders(self):
        svc = _FakeService()
        os.environ["NEST_SELF_AWARE"] = "0"
        os.environ["NEST_SYSTEM_PROMPT"] = "Model={model} URL={api_url} CTX={ctx}"
        text = self_aware.build_local_system_prompt(svc)
        self.assertEqual(text, "Model=ouroboros-nemochonk-95b-zipf3-v2 URL=http://127.0.0.1:8080 CTX=262,144")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prompt.txt"
            p.write_text("FromFile {model} {modalities}", encoding="utf-8")
            os.environ["NEST_SYSTEM_PROMPT_FILE"] = str(p)
            self.assertEqual(
                self_aware.build_local_system_prompt(svc),
                "FromFile ouroboros-nemochonk-95b-zipf3-v2 text, image",
            )


if __name__ == "__main__":
    unittest.main()
