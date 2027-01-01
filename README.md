# laylow

A private, local LLM chat app with an inference engine written from scratch in C++17.

- **Engine** (`engine/`): GGUF loader, BPE tokenizer, Llama transformer with KV cache, sampling
- **API** (`api/`): FastAPI with streamed replies, document retrieval (RAG) and memory
- **UI** (`frontend/`): React chat

The C++ engine runs TinyLlama. Other models, and formats the engine does not
support, go through llama-cpp-python.

## Build and run

Windows, with CMake, Ninja, a MinGW-w64 g++, Python and Node.js. The Python
packages are `fastapi uvicorn sse-starlette python-multipart llama-cpp-python
sentence-transformers pymupdf numpy`.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python laylow.py
```

If the project folder has moved, add `--fresh` to the first command.
`laylow.py` downloads TinyLlama if `models/` is empty.

The engine also works on its own. Results go to stdout and logs to stderr:

```
build\laylow.exe models\tinyllama.gguf "What is the capital of France?" 50
build\laylow.exe models\tinyllama.gguf --benchmark
```

## Performance

TinyLlama 1.1B Q4_0 on a Core Ultra 7 155H, 8 threads, short prompts:

| Engine | Decode |
|---|---|
| laylow | 1.4-3.9 tok/s |
| llama.cpp | 47 tok/s |

These are preliminary: the runs were on a laptop without controlled power or
thermal conditions, which is why laylow's range is so wide.

**Correction:** the commit history claims 8.8 tok/s and an 895x speedup. That
benchmark did not reset the KV cache between prompts, so two of its three
prompts did almost no work. The figures are not valid.

The main known costs are expanding quantized weights to float32, starting new
threads for every matrix product, and not using SIMD kernels.

## Correctness

```
python -m unittest discover -s tests -t .
```

The tests compare next-token logits with llama.cpp and token ids with
TinyLlama's official tokenizer. Tests that need the engine or a model are
skipped if it is missing.

## Limitations

- The engine supports the `llama` architecture with F32, Q4_0, Q8_0 and Q6_K
  weights, an embedded BPE merge table and a RoPE base of 10000. It refuses
  anything else.
- The model is reloaded for every chat message.
- Weights are held in memory as float32 (about 4.4 GB for TinyLlama).
