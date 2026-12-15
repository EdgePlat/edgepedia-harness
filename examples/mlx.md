# MLX on a Mac

Serve Gemma 4 E4B (~5.2 GB download) with `mlx_lm.server` (port 8080):

```
mlx_lm.server --model mlx-community/gemma-4-e4b-it-4bit --port 8080
```

Then, from the harness folder (`mlx_lm.server` shares port 8080 with `llama.cpp`, so `--runner mlx` is required for the harness to send the MLX model name):

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/gemma-4-e4b.json --runner mlx
```

For larger Macs (48 GB+ unified memory), Qwen 4 35B is a 32.2 GB download (`mlx-community/Qwen4-35B-A3B-4bit`, `--model models/qwen-4-35b.json`).

Note: stock `mlx_lm.server` currently ignores `tool_choice: "none"`, so on offer calls a model may occasionally emit a tool call (which the harness treats as choosing no preloaded articles before answering with `ask_edgepedia`).

The MLX repositories are under `runners.mlx` in each model file; `null` means none that stock `mlx_lm` loads.
