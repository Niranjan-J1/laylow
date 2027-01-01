"""Checks the C++ engine against llama.cpp. Needs build/laylow.exe and models/tinyllama.gguf."""
import re
import subprocess
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

from api import bridge

MODEL = bridge.MODELS_DIR / "tinyllama.gguf"
Q2_MODEL = bridge.MODELS_DIR / "tinyllama-q2.gguf"
needs_engine = unittest.skipUnless(
    bridge.ENGINE_PATH.exists() and MODEL.exists(), "engine or model missing")


def run(*args, text="", model=MODEL):
    return subprocess.run([str(bridge.ENGINE_PATH), str(model), *args],
                          input=text.encode("utf-8"), capture_output=True, timeout=120)


@needs_engine
class AgainstLlamaCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from llama_cpp import Llama
        cls.ref = Llama(str(MODEL), n_ctx=256, n_threads=8, logits_all=True, verbose=False)

    def test_logits(self):
        text = "<|user|>\nWhat is the capital of France?</s>\n<|assistant|>\n"
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "logits.bin"
            result = run("--dump-logits", str(out), text=text)
            self.assertEqual(result.returncode, 0, result.stderr)
            got = np.fromfile(out, dtype=np.float32)
        ids = self.ref.tokenize(text.encode(), special=True)
        self.ref.reset()
        self.ref.eval(ids)
        want = np.array(self.ref.scores[len(ids) - 1])
        cosine = got @ want / (np.linalg.norm(got) * np.linalg.norm(want))
        self.assertGreater(cosine, 0.999)
        self.assertEqual(got.argmax(), want.argmax())


@needs_engine
class EngineCli(unittest.TestCase):
    def test_tokenizer(self):
        # Expected ids come from TinyLlama's official tokenizer.json. llama.cpp
        # is no reference here: this GGUF's token scores are all zero, which
        # makes it split repeated spaces differently.
        cases = {
            "The meaning of life": [1, 450, 6593, 310, 2834],
            "<|user|>\nHi</s>\n<|assistant|>\n":
                [1, 529, 29989, 1792, 29989, 29958, 13, 18567, 2, 29871, 13,
                 29966, 29989, 465, 22137, 29989, 29958, 13],
            "caf\u00e9 \u4f60\u597d \U0001f600  two  spaces\n\ttab":
                [1, 274, 28059, 29871, 30919, 31076, 29871, 243, 162, 155, 131,
                 29871, 1023, 29871, 8162, 13, 12, 3891],
        }
        for text, want in cases.items():
            with self.subTest(text=ascii(text)):
                got = [int(t) for t in run("--tokenize", text=text).stdout.split()]
                self.assertEqual(got, want)

    def test_benchmark_prompts_run_at_similar_speed(self):
        # The old benchmark kept a stale cache, so later prompts did no work
        # and looked about 30x faster than the first. The limit is loose because
        # laptop throttling alone can cause a 3x spread.
        out = run("--benchmark").stdout.decode()
        speeds = [float(s) for s in re.findall(r"  decode .* ([\d.]+) tok/s", out)]
        self.assertEqual(len(speeds), 3, out)
        self.assertLess(max(speeds) / min(speeds), 8, out)

    def test_stdout_is_only_the_reply(self):
        text = "<|user|>\nWhat is the capital of France?</s>\n<|assistant|>\n"
        out = run("--stdin", "--temp", "0", "--max-tokens", "12", text=text).stdout.decode()
        self.assertIn("Paris", out)
        self.assertNotIn("GGUF", out)

    @unittest.skipUnless(Q2_MODEL.exists(), "Q2 model missing")
    def test_unsupported_quantization_is_refused(self):
        result = run("--stdin", text="Hi", model=Q2_MODEL)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"unsupported tensor type", result.stderr)

    def test_prompt_longer_than_context_is_refused(self):
        result = run("--stdin", text="word " * 2100)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"context", result.stderr)


@needs_engine
class Bridge(unittest.TestCase):
    def test_history_reaches_the_engine(self):
        messages = [
            {"role": "user", "content": "My dog is called Biscuit."},
            {"role": "assistant", "content": "Nice name!"},
            {"role": "user", "content": "What is my dog called?"},
        ]
        def direct(msgs):
            return run("--stdin", "--temp", "0", "--max-tokens", "10",
                       text=bridge._format_prompt(msgs)).stdout.decode()

        got = "".join(bridge._generate_cpp("tinyllama", messages, 10, 0.0, 1.0))
        self.assertEqual(got, direct(messages))
        self.assertNotEqual(got, direct(messages[-1:]))

    def test_closing_the_stream_stops_the_engine(self):
        real, started = subprocess.Popen, []

        def spy(*args, **kwargs):
            started.append(real(*args, **kwargs))
            return started[-1]

        with unittest.mock.patch.object(bridge.subprocess, "Popen", spy):
            stream = bridge._generate_cpp(
                "tinyllama", [{"role": "user", "content": "Tell me a story"}], 200, 0.0, 1.0)
            next(stream)
            stream.close()
        self.assertIsNotNone(started[0].poll())


if __name__ == "__main__":
    unittest.main()
