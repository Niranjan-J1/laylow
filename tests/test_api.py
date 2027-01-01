"""API tests with a fake model. Never touches the real memory.json or docs_store."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from api import bridge, main, memory
from api.models import ChatRequest


class ModelLookup(unittest.TestCase):
    def test_exact_name_wins_over_prefix(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(bridge, "MODELS_DIR", Path(d)):
            for name in ("tinyllama-q2.gguf", "tinyllama.gguf"):
                (Path(d) / name).touch()
            self.assertEqual(bridge._find_model("tinyllama").name, "tinyllama.gguf")
            self.assertEqual(bridge._find_model("tinyllama-q").name, "tinyllama-q2.gguf")
            with self.assertRaises(FileNotFoundError):
                bridge._find_model("missing")

    def test_unsupported_model_falls_back(self):
        def refuse(*args):
            raise bridge.UnsupportedModelError("Q2_K")
            yield

        with mock.patch.object(bridge, "ENGINE_PATH", Path(__file__)), \
             mock.patch.object(bridge, "_generate_cpp", refuse), \
             mock.patch.object(bridge, "_generate_llama_cpp", lambda *a: iter(["ok"])):
            self.assertEqual(list(bridge.generate_stream("tinyllama-q2", [], 1, 0, 1)), ["ok"])


class ChatStream(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for target, name, value in [
            (memory, "MEMORY_FILE", Path(tmp.name) / "memory.json"),
            (main.rag, "retrieve", lambda *a, **k: ["The code is 1234."]),
            (bridge, "list_models", lambda: [{"id": "fake"}]),
        ]:
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def events(self, generate):
        with mock.patch.object(bridge, "generate_stream", generate):
            response = await main.chat(ChatRequest(
                model="fake", messages=[{"role": "user", "content": "Hello"}]))
            async for event in response.body_iterator:
                yield event

    async def test_tokens_arrive_while_generating(self):
        progress, prompts = [], []

        def generate(messages, **kwargs):
            prompts.append(messages)
            for token in ("a", "b"):
                progress.append(token)
                yield token

        seen = []
        async for event in self.events(generate):
            if event["event"] == "token":
                seen.append(list(progress))
        self.assertEqual(seen, [["a"], ["a", "b"]])
        self.assertIn("1234", prompts[0][0]["content"])

    async def test_failure_is_reported(self):
        def generate(**kwargs):
            yield "partial"
            raise RuntimeError("engine died")

        events = [e async for e in self.events(generate)]
        self.assertEqual(events[-1]["event"], "error")
        self.assertIn("engine died", events[-1]["data"])


if __name__ == "__main__":
    unittest.main()
