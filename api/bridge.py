import codecs
import os
import glob
import subprocess
import tempfile
from pathlib import Path

MODELS_DIR  = Path(__file__).parent.parent / "models"
ENGINE_PATH = Path(__file__).parent.parent / "build" / "laylow.exe"

# llama-cpp-python fallback
_llama_models: dict = {}

def get_models_dir() -> Path:
    MODELS_DIR.mkdir(exist_ok=True)
    return MODELS_DIR

def list_models() -> list[dict]:
    models = []
    for path in glob.glob(str(MODELS_DIR / "*.gguf")):
        p = Path(path)
        if p.stat().st_size < 100 * 1024 * 1024:
            continue
        models.append({
            "id":      p.stem,
            "name":    p.stem,
            "path":    str(p),
            "size_mb": int(p.stat().st_size / 1024 / 1024)
        })
    return models

def _find_model(model_id: str) -> Path:
    """Exact name first, so "tinyllama" never picks up "tinyllama-q2"."""
    exact = MODELS_DIR / f"{model_id}.gguf"
    if exact.exists():
        return exact
    matches = sorted(MODELS_DIR.glob(f"{glob.escape(model_id)}*.gguf"))
    if not matches:
        raise FileNotFoundError(f"Model '{model_id}' not found")
    return matches[0]

def _format_prompt(messages: list[dict]) -> str:
    prompt = ""
    for msg in messages:
        if msg["role"] == "system":
            prompt += f"<|system|>\n{msg['content']}</s>\n"
        elif msg["role"] == "user":
            prompt += f"<|user|>\n{msg['content']}</s>\n"
        elif msg["role"] == "assistant":
            prompt += f"<|assistant|>\n{msg['content']}</s>\n"
    prompt += "<|assistant|>\n"
    return prompt

def _get_llama_model(model_id: str):
    if model_id in _llama_models:
        return _llama_models[model_id]
    model_path = _find_model(model_id)
    from llama_cpp import Llama
    llm = Llama(
        model_path=str(model_path),
        n_ctx=2048,
        n_threads=os.cpu_count(),
        verbose=False
    )
    _llama_models[model_id] = llm
    return llm

def generate_stream(model_id: str, messages: list[dict],
                    max_tokens: int, temperature: float, top_p: float):
    """
    Use C++ engine if available, fall back to llama-cpp-python.
    C++ engine is used for tinyllama (our tested model).
    llama-cpp-python is used for phi3-mini and other models.
    """
    use_cpp_engine = ENGINE_PATH.exists() and "tinyllama" in model_id.lower()

    if use_cpp_engine:
        try:
            yield from _generate_cpp(model_id, messages, max_tokens,
                                     temperature, top_p)
            return
        except UnsupportedModelError as e:
            # Raised before any output, so switching backend is safe
            print(f"C++ engine cannot run {model_id}, using llama.cpp: {e}")

    yield from _generate_llama_cpp(model_id, messages, max_tokens,
                                    temperature, top_p)

class UnsupportedModelError(RuntimeError):
    """The C++ engine does not implement this model's format."""

def _generate_cpp(model_id: str, messages: list[dict], max_tokens: int,
                  temperature: float, top_p: float):
    """Stream from the custom C++ engine: prompt on stdin, text on stdout."""
    cmd = [str(ENGINE_PATH), str(_find_model(model_id)), "--stdin",
           "--max-tokens", str(max_tokens),
           "--temp", str(temperature), "--top-p", str(top_p)]

    # Logs go to a file rather than a pipe, which could fill up and deadlock
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=log)
        try:
            try:
                proc.stdin.write(_format_prompt(messages).encode("utf-8"))
                proc.stdin.close()
            except OSError:
                pass  # engine exited early; its exit code is checked below

            # A character may be split across tokens, so decode incrementally
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            while data := proc.stdout.read1(4096):
                if text := decoder.decode(data):
                    yield text
            if text := decoder.decode(b"", final=True):
                yield text

            if proc.wait() != 0:
                log.seek(0)
                lines = log.read().decode("utf-8", "replace").strip().splitlines()
                detail = lines[-1] if lines else f"exit code {proc.returncode}"
                if proc.returncode == 2:
                    raise UnsupportedModelError(detail)
                raise RuntimeError(f"C++ engine failed: {detail}")
        finally:
            # Also reached when the client disconnects mid-generation
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()

def _generate_llama_cpp(model_id: str, messages: list[dict],
                         max_tokens: int, temperature: float, top_p: float):
    """Stream from llama-cpp-python."""
    llm    = _get_llama_model(model_id)
    prompt = _format_prompt(messages)

    stream = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=True,
        echo=False,
        stop=["</s>", "<|user|>", "<|system|>", "<|assistant|>"]
    )

    for chunk in stream:
        token = chunk["choices"][0]["text"]
        if token:
            yield token