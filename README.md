# Edgepedia harness

A small Python program that lets a chat model answer from Edgepedia: it finds the Edgepedia articles a question names, lets the model choose which to read in full, and after the answer prints the address of each article given to the model in full. Python 3.9 or later, standard library only.

Download the Edgepedia 2.2.0 corpus (English, four sizes):

- Hugging Face: https://huggingface.co/datasets/EdgePlat/edgepedia
- Edgepedia: https://www.edgepedia.org/downloads

Repository: https://github.com/EdgePlat/edgepedia-harness

## Start here

```
git clone https://github.com/EdgePlat/edgepedia-harness
```

Start a model on this machine with llama.cpp (it downloads the weights on first run; `llama-server` comes with llama.cpp, [installed as its page says](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md)):

```
llama-server -hf ggml-org/gemma-4-E4B-it-GGUF:Q4_0 --jinja --port 8080
```

The model server keeps running. In a second terminal, from the `edgepedia-harness` folder, ask:

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/gemma-4-e4b.json
```

Or keep a conversation going, one question per line, with `python3 -m edgepedia chat --model models/gemma-4-e4b.json`.

Lookups work before anything is downloaded: they go to www.edgepedia.org. To look things up without the internet, download a corpus size and build the local index (below).

The model runs on this machine by default: llama.cpp at `http://127.0.0.1:8080/v1`. `--runner` picks another runner (a program that serves a model on this machine), and `--hosted` calls the model file's hosted endpoint instead. When nothing answers at the local address, the harness says so and names [examples/llama-cpp.md](examples/llama-cpp.md). Ollama and LM Studio need their context window raised as their example files say: their default of 4,096 tokens is too small for the up to three full articles the harness puts ahead of a question.

## How a question is answered

Each question takes up to two calls to the model, plus one for each `ask_edgepedia` round:

1. The program looks for up to three Edgepedia articles for the question, without the model. Offline, it takes every run of one to six words in the question and looks for an article with exactly that title or another name, longest run first, skipping single common words such as "how" and "the". Online, it takes the first three results of www.edgepedia.org's search, leaving out any the search marks as a guess at a misspelling; when that leaves fewer than three, it searches the question's own groups of uncommon words ("koalas" in "What do koalas eat?") for the rest.
2. If it finds any, it shows the model their titles, addresses, and snippets after the question, and asks which of them, read in full, would help.
3. It then asks the question again from the same starting point, with the articles the model chose placed in full ahead of it, or with the question alone if it chose none or none were found. This reply is the answer.
4. In `"mode": "tools"`, that second call also offers the model one tool, `ask_edgepedia`, which takes a subject's name or a short question and returns the best-matching article in full and the titles of up to two more. In `"mode": "prefetch"`, for a model or endpoint without tool calling, it offers none.
5. After the answer, the program prints "Edgepedia articles:" and the address of each article given to the model in full (chosen from the offer or returned by `ask_edgepedia`; offline articles whose full text is not in the downloaded size are given as snippets and are not listed).

The conversation kept between questions in `chat` holds only your questions and the model's answers, never the articles, so every call starts with the same messages and a local runner such as llama.cpp can reuse its cached work on them.

## Where lookups go

- **Auto** (the default): the harness asks www.edgepedia.org whether it answers (the result is remembered for a minute). If it does, lookups use the live API, which has the latest articles and the other languages. If it does not, lookups use the local index; with no index, the harness says which command builds one and stops. If a live lookup fails on the network, or the site answers that it has had too many requests, that lookup goes to the local index.
- **Online** (`--online`): always the live API.
- **Offline** (`--offline`): always the local index.

Online, www.edgepedia.org receives each prompt and each lookup the model makes (up to 300 characters each) as a search, and the address of each article read; in auto mode, also a health check. Offline, nothing is sent. With `--hosted`, the conversation, the offered and chosen articles included, goes to the model file's hosted endpoint.

## Languages

The live API serves 31 languages. English, Arabic (`ar`), and Hindi (`hi`) hold all 521,111 articles, and Simplified Chinese (`zh`) holds nearly all of them; Spanish (`es`) has over 42,000 articles and is growing; and 26 additional languages are rolling out with a small initial set live today: French (`fr`), Bengali (`bn`), Portuguese (`pt`), Indonesian (`id`), Urdu (`ur`), Russian (`ru`), German (`de`), Japanese (`ja`), Punjabi (`pa`), Marathi (`mr`), Vietnamese (`vi`), Telugu (`te`), Turkish (`tr`), Filipino (`tl`), Tamil (`ta`), Persian (`fa`), Korean (`ko`), Thai (`th`), Italian (`it`), Gujarati (`gu`), Kannada (`kn`), Burmese (`my`), Polish (`pl`), Ukrainian (`uk`), Odia (`or`), and Malayalam (`ml`). Any article not yet translated comes back in English. Pass `--lang` (such as `--lang zh` for Simplified Chinese or `--lang ar` for Arabic) to set the language for the automatic offer and as the default when `ask_edgepedia` does not specify one; in `"mode": "tools"`, the model can also pass a language code on each `ask_edgepedia` call. Offline, the corpus is English.

## The corpus

Download: https://huggingface.co/datasets/EdgePlat/edgepedia, and a copy at https://www.edgepedia.org/downloads for where Hugging Face cannot be reached.

The Edgepedia 2.2.0 corpus comes in four sizes. Every size carries the catalog and aliases of all 521,111 articles, so the local index finds any article by title, alias, or snippet; each result says whether its full text is `"local"` or `"online"`, and an article whose text is not downloaded reads offline as its snippet and address. The harness needs the gzipped JSON Lines shards, the catalog, the aliases, `manifest.json`, `CHECKSUMS.sha256`, and `LICENSE.md`; the Parquet files in each size hold the same rows for other tools.

| Size | Articles with full text | Download, whole folder | What the harness needs | Local index |
|---|---|---|---|---|
| `edgepedia-en-2.2.0-full` | 521,111 | 4.91 GB | 2.37 GB | 3.46 GB |
| `edgepedia-en-2.2.0-top200k` | 200,000 | 2.11 GB | 1.06 GB | 1.83 GB |
| `edgepedia-en-2.2.0-top100k` | 100,000 | 1.15 GB | 604 MB | 1.28 GB |
| `edgepedia-en-2.2.0-top50k` | 50,000 | 643 MB | 367 MB | 1.00 GB |

To look things up offline, download a size, build the local index, and ask with `--offline`:

```
python3 -m edgepedia download top50k
python3 -m edgepedia build-index
python3 -m edgepedia ask "Who was Tewodros II?" --model models/gemma-4-e4b.json --offline
```

`download` takes `top50k`, `top100k`, `top200k`, or `full`, and puts the files the harness needs in `~/edgepedia/edgepedia-en-2.2.0-<size>/` (`--to` picks another folder). It downloads from Hugging Face and, when Hugging Face cannot be reached, says so and uses the copy at www.edgepedia.org; `--from` names another address under which the release folders sit. It checks every file against its sha256, resumes a file cut short, and skips one already whole. `build-index` reads the release folder that `download` wrote (or the folder it is given) and writes `~/edgepedia/index.sqlite` (`--out` picks another index file); it prints records done of the total, and fails without touching an older index if a file is missing or cut short.

On two CPU cores with under 700 MiB of memory, building the index took 1.6 minutes for the top 50,000, 2.0 for the top 100,000, 3.1 for the top 200,000, and 6.4 for the full size.

## Commands

Ask one question (`python3 -m edgepedia ask`), keep a conversation (`python3 -m edgepedia chat`, one question per line until the end of input), or ask a short fixed list and print each transcript, whether an article was given to the model in full, and whether it came from the offer or from `ask_edgepedia` (`python3 smoke.py`; all three take the same flags):

```
python3 smoke.py --model models/gemma-4-e4b.json
```

| Flag | What it does |
|---|---|
| `--model FILE` | a model file in `models/` (optional when `--model-name` is passed, with `--runner` or `--base-url`) |
| `--online` / `--offline [INDEX]` | force the live API or the local index (default: auto) |
| `--index PATH` | the local index (default `~/edgepedia/index.sqlite`) |
| `--lang CODE` | the language for the automatic offer and default for `ask_edgepedia` when it names none (default `en`, English) |
| `--runner NAME` | the local runner, at its usual address: `llama.cpp` (port 8080, the default), `ollama` (11434), `lm-studio` (1234), `vllm` (8000), or `mlx` (8080) |
| `--hosted` | the model file's hosted endpoint (OpenRouter) instead of a local runner |
| `--base-url URL --model-name NAME` | any OpenAI-style endpoint, without editing a model file |
| `--api-key-env NAME` | the environment variable that holds the `--base-url` endpoint's key |
| `--timeout SECONDS` | how long to wait for each model reply (default 600; a local runner may take minutes to load a model) |

To use a model that is not one of the five, leave out `--model` and pass `--model-name` with either `--runner` (for a local runner at its usual address) or `--base-url` (and `--api-key-env` if the endpoint needs a key); it runs in tools mode with the model files' limits.

The model's name for each runner comes from the model file: `weights.gguf` for llama.cpp, `weights.huggingface` for vLLM, and `runners.ollama`, `runners.lm_studio`, or `runners.mlx` for the others.

## Long articles

An article longer than the model file's `read_max_chars` (16,000 characters) is cut at a section boundary before the model sees it, whether it was chosen from the offer or returned by `ask_edgepedia`. Every article ends with its credit block, cut or not. An article the local copy does not hold reaches the model as its snippet and address. In tools mode a question gets up to six rounds of `ask_edgepedia` calls.

## Runners

`examples/` has one file per runner, each starting an endpoint for one model and giving the commands for it: [llama.cpp](examples/llama-cpp.md), [Ollama](examples/ollama.md), [LM Studio](examples/lm-studio.md), [vLLM](examples/vllm.md), [MLX on a Mac](examples/mlx.md), and [OpenRouter](examples/openrouter.md). `examples/mcp.json` is a settings example for apps that speak MCP; it connects to the live online MCP server at `https://www.edgepedia.org/mcp`.

## Five models

Each file in `models/` names the model's weights on Hugging Face and each runner's own name for it; `null` means none was found.

| File | Weights | GGUF | Ollama | LM Studio | MLX | OpenRouter |
|---|---|---|---|---|---|---|
| `deepseek-4.1-flash-1214.json` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | null | null | null | null | `deepseek/deepseek-v4.1-flash-1214` |
| `glm-5.3-flash.json` | `zai-org/GLM-5.3-Flash` | `ggml-org/GLM-5.3-Flash-GGUF` | null | null | `mlx-community/GLM-5.3-Flash-4bit` | `z-ai/glm-5.3-flash` |
| `inkling-2-mini.json` | `thinkingmachines/Inkling-2-Mini` | `ggml-org/Inkling-2-Mini-GGUF` | `inkling-2-mini:26b-a5b` | `thinkingmachines/inkling-2-mini` | `mlx-community/Inkling-2-Mini-4bit` | `thinkingmachines/inkling-2-mini` |
| `qwen-4-35b.json` | `Qwen/Qwen4-35B-A3B` | `ggml-org/Qwen4-35B-A3B-GGUF` | `qwen4:35b-a3b` | `qwen/qwen4-35b-a3b` | `mlx-community/Qwen4-35B-A3B-4bit` | `qwen/qwen4-35b-a3b` |
| `gemma-4-e4b.json` | `google/gemma-4-E4B-it` | `ggml-org/gemma-4-E4B-it-GGUF` | `gemma4:e4b` | `google/gemma-4-e4b` | `mlx-community/gemma-4-e4b-it-4bit` | null |

Every model gets the same system prompt, `prompts/system.md` (which mentions `ask_edgepedia` in both modes); the offer's words are `prompts/offer.md`, and the line above the chosen articles is `prompts/articles.md`. `"mode"` decides only whether the answer call offers `ask_edgepedia` (`"tools"`) or no tool (`"prefetch"`).

## In Python

Run from this folder, or add this folder to `PYTHONPATH`. `read()` defaults to `max_chars=6000` (pass `max_chars=None` for the full article):

```python
from edgepedia import Edgepedia

ep = Edgepedia()                                   # auto; also mode="live" or mode="offline", index_path="..."
ep.search("Tewodros II", k=5, lang="en")           # [{"id", "title", "url", "snippet", "where", "lang", "match"}]
ep.read("tewodros-ii", lang="en")                  # {"id", "title", "url", "snippet", "markdown", "truncated", "sections", "where", "lang"}
ep.read("tewodros-ii", max_chars=None)             # full article, uncut
ep.read("tewodros-ii", section="Reforms")          # one section
ep.read("https://www.edgepedia.org/zh/富士山")      # an address with a language folder reads in that language
```

## Tests

```
python3 -m unittest discover -s tests
```

Published by EdgePlat. License: Edgepedia Community License 1.1, in [LICENSE.md](LICENSE.md).
