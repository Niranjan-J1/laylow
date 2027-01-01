#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "gguf.h"
#include "tokenizer.h"
#include "transformer.h"

// stdout carries results only; all logging goes to stderr.

using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static void usage() {
    std::cerr <<
        "laylow v0.1.0 - local LLM inference engine\n\n"
        "Usage: laylow <model.gguf> [prompt] [max_tokens]\n"
        "       laylow <model.gguf> --benchmark\n"
        "       laylow <model.gguf> --stdin [options]    complete a raw prompt\n"
        "       laylow <model.gguf> --tokenize           print token ids of stdin\n"
        "       laylow <model.gguf> --dump-logits FILE   float32 logits for stdin\n\n"
        "Options: --max-tokens N  --temp T  --top-p P  --seed S\n";
}

static void run_benchmark(laylow::Transformer& model, const laylow::Tokenizer& tok) {
    const std::vector<std::string> prompts = {
        "Once upon a time",
        "The meaning of life",
        "Python is a programming language"
    };
    const int gen_tokens = 20;

    model.forward(tok.encode("Hello")); // warm up

    int prefill_tokens = 0, decode_tokens = 0;
    double prefill_time = 0.0, decode_time = 0.0;
    std::cout << std::fixed << std::setprecision(2);

    for (const auto& p : prompts) {
        model.reset_cache(); // every prompt is an independent sequence
        auto ids = tok.encode(p);
        const int n_prompt = (int)ids.size();

        auto start = Clock::now();
        auto logits = model.forward(ids);
        double prefill = seconds_since(start);

        // EOS is ignored so every run does the same amount of work
        start = Clock::now();
        for (int i = 0; i < gen_tokens; i++) {
            ids.push_back(model.sample_greedy(logits));
            logits = model.forward(ids);
        }
        double decode = seconds_since(start);

        std::cout << "Prompt: \"" << p << "\"\n"
                  << "  prefill " << n_prompt << " tokens, "
                  << n_prompt / prefill << " tok/s\n"
                  << "  decode  " << gen_tokens << " tokens, "
                  << gen_tokens / decode << " tok/s" << std::endl;

        prefill_tokens += n_prompt;   prefill_time += prefill;
        decode_tokens  += gen_tokens; decode_time  += decode;
    }

    std::cout << "\nPrefill: " << prefill_tokens / prefill_time << " tok/s\n"
              << "Decode:  " << decode_tokens / decode_time << " tok/s\n"
              << "Threads: " << laylow::kNumThreads << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) { usage(); return 0; }

    try {
        std::string mode = "chat", prompt, logits_path;
        int   max_new_tokens = 30;
        float temp = 0.8f, top_p = 0.95f;
        unsigned seed = (unsigned)std::time(nullptr);
        int positional = 0;

        for (int i = 2; i < argc; i++) {
            std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("missing value for " + arg);
                return argv[i];
            };
            if      (arg == "--benchmark" || arg == "--stdin" || arg == "--tokenize") mode = arg;
            else if (arg == "--dump-logits") { mode = arg; logits_path = value(); }
            else if (arg == "--max-tokens") max_new_tokens = std::stoi(value());
            else if (arg == "--temp")       temp  = std::stof(value());
            else if (arg == "--top-p")      top_p = std::stof(value());
            else if (arg == "--seed")       seed  = (unsigned)std::stoul(value());
            else if (positional == 0) { prompt = arg; positional++; }
            else if (positional == 1) { max_new_tokens = std::stoi(arg); positional++; }
            else throw std::runtime_error("unexpected argument: " + arg);
        }

        if (mode == "chat") {
            if (prompt.empty()) prompt = "Once upon a time";
            prompt = "<|system|>\nYou are a helpful assistant.</s>\n"
                     "<|user|>\n" + prompt + "</s>\n<|assistant|>\n";
        } else if (mode != "--benchmark") {
#ifdef _WIN32
            _setmode(_fileno(stdin),  _O_BINARY);
            _setmode(_fileno(stdout), _O_BINARY);
#endif
            prompt.assign(std::istreambuf_iterator<char>(std::cin), {});
        }

        auto gguf = laylow::gguf_load(argv[1]);
        laylow::Tokenizer tok;
        tok.load_from_gguf(gguf.metadata);

        if (mode == "--tokenize") {
            for (int id : tok.encode(prompt)) std::cout << id << ' ';
            std::cout << std::endl;
            return 0;
        }

        laylow::Transformer model;
        model.load(gguf);

        if (mode == "--benchmark") { run_benchmark(model, tok); return 0; }

        auto ids = tok.encode(prompt);
        std::cerr << "Prompt: " << ids.size() << " tokens" << std::endl;
        if ((int)ids.size() >= model.cfg.n_ctx)
            throw std::runtime_error("prompt is " + std::to_string(ids.size()) +
                " tokens, but the model's context is " + std::to_string(model.cfg.n_ctx));

        if (mode == "--dump-logits") {
            auto logits = model.forward(ids);
            std::ofstream out(logits_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(logits.data()),
                      (std::streamsize)(logits.size() * sizeof(float)));
            if (!out) throw std::runtime_error("cannot write " + logits_path);
            return 0;
        }

        srand(seed);
        auto start = Clock::now();
        int count = 0;
        while (count < max_new_tokens && (int)ids.size() <= model.cfg.n_ctx) {
            auto logits = model.forward(ids);
            model.apply_rep_penalty(logits, ids);
            int next = temp <= 0.0f ? model.sample_greedy(logits)
                                    : model.sample_topp(logits, temp, top_p);
            if (next == tok.eos_id) break;

            std::cout << tok.decode({next}) << std::flush;
            if (!std::cout) return 0; // reader went away
            ids.push_back(next);
            count++;
        }
        if (mode == "chat") std::cout << std::endl;
        std::cerr << "Generated " << count << " tokens in " << std::fixed
                  << std::setprecision(1) << seconds_since(start)
                  << "s (including prompt)" << std::endl;

    } catch (const laylow::UnsupportedModel& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
