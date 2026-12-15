# llama.cpp

llama.cpp is the default: with no runner flag, the harness calls `llama-server` at its own address, `http://127.0.0.1:8080/v1`.

Start `llama-server` with Gemma 4 E4B, loaded from Hugging Face (it downloads the file on first run):

```
llama-server -hf ggml-org/gemma-4-E4B-it-GGUF:Q4_0 --jinja --port 8080
```

Then, from the harness folder:

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/gemma-4-e4b.json
```

The other models, the same way (the GGUF repository is each model file's `weights.gguf`). Inkling 2 Mini, a 17.6 GB download:

```
llama-server -hf ggml-org/Inkling-2-Mini-GGUF:IQ4_NL --jinja --port 8080
```

Qwen 4 35B, a 32.9 GB download:

```
llama-server -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --jinja --port 8080
```

GLM 5.3 Flash, a 110 GB download:

```
llama-server -hf ggml-org/GLM-5.3-Flash-GGUF:Q2_K_S --jinja --port 8080
```

DeepSeek V4.1 Flash 1214 has no GGUF yet.

If `llama-server` auto-fits the context window below 32,768 tokens on a memory-constrained machine or older build, add `-c 32768` (or `--fit-ctx 32768`) so up to three full articles fit alongside the reply.
