# laylow

> Private, local AI that runs on your CPU.
> Your chats and documents stay on your device.

## Demo

https://youtu.be/awQwayaHODA

## What it is

laylow is a chat app built on an LLM inference engine written from scratch in
C++17. The engine reads quantized GGUF files directly, without llama.cpp, ONNX
or PyTorch. A React UI talks to a local FastAPI server, which runs the engine.

The C++ engine runs TinyLlama. Other models, and formats the engine does not
support, go through llama-cpp-python.

## Performance

TinyLlama 1.1B Q4_0 on a Core Ultra 7 155H, 8 threads, short prompts:

| Engine | Decode |
|---|---|
| laylow | 1.4-3.9 tok/s |
| llama.cpp | 47 tok/s |

These are preliminary: the runs were on a laptop without controlled power or
thermal conditions, which is why laylow's range is so wide.

**Correction:** earlier versions of this README claimed up to 99.6 tok/s, a
9.1 tok/s average and an 895x KV cache speedup. The benchmark did not reset the
KV cache between prompts, so some prompts did almost no work. Those figures are
not valid.

The main known costs are expanding quantized weights to float32, starting new
threads for every matrix product, and not using hand-written SIMD kernels.
Fixing these is the next step.

## Features

- **Local by default:** chats and documents are processed on your machine. The
  internet is used only to download the chat model and, on first use, the
  document search model.
- **Document Q&A (RAG):** upload PDF, TXT or Markdown files and ask about them
- **Memory:** remembers facts across conversations
- **Streaming replies** and several chats in a sidebar
- **Model settings:** temperature and token limit

## Architecture

```
Browser  (React + Vite)
    |
FastAPI server           /chat (SSE)  /models  /documents  /memory
    |
C++ inference engine     or llama-cpp-python for other models
    |
Quantized GGUF model
```

### The C++ engine

| Component | Details |
|---|---|
| GGUF parser | F32, Q4_0, Q8_0 and Q6_K weights |
| Transformer | Grouped-query attention, RoPE, RMSNorm, SwiGLU |
| KV cache | Evaluates only new tokens on each step |
| Matrix products | Split by row across 8 threads |
| BPE tokenizer | Merge rules loaded from model metadata |
| Sampling | Greedy, temperature and top-p, with repetition penalty |

## Build and run

Windows, with CMake, Ninja, a MinGW-w64 g++, Python and Node.js. 16 GB of RAM
is recommended.

```
git clone https://github.com/Niranjan-J1/laylow.git
cd laylow
pip install fastapi uvicorn sse-starlette python-multipart llama-cpp-python sentence-transformers pymupdf numpy
cmake --fresh -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python laylow.py
```

`laylow.py` downloads TinyLlama if `models/` is empty, then opens the UI at
http://localhost:3000. Put other GGUF models in `models/`.

The engine also works on its own. Results go to stdout and logs to stderr:

```
build\laylow.exe models\tinyllama.gguf "What is the capital of France?" 50
build\laylow.exe models\tinyllama.gguf --benchmark
```

## Tests

```
python -m unittest discover -s tests -t .
```

The tests compare next-token logits with llama.cpp and token ids with
TinyLlama's official tokenizer. Tests that need the engine or a model are
skipped if it is missing.

## API

The server runs at http://localhost:8080.

```
POST   /chat           streaming chat (SSE)
GET    /models         available models
POST   /documents      upload a PDF, TXT or Markdown file
GET    /documents      uploaded documents
GET    /memory         remembered facts
DELETE /memory         clear remembered facts
GET    /conversations  conversation history
GET    /health         server status
```

## Limitations

- The engine supports the `llama` architecture with an embedded BPE merge table
  and a RoPE base of 10000. It refuses anything else.
- The model is reloaded for every chat message.
- Weights are held in memory as float32 (about 4.4 GB for TinyLlama).
- Every model gets TinyLlama's chat prompt format, which may reduce the quality
  of others.

## License

MIT
