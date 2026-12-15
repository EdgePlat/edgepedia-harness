# MLX on a Mac

Serve Qwen 4 35B with `mlx_lm.server` (port 8080):

```
mlx_lm.server --model mlx-community/Qwen4-35B-A3B-4bit --port 8080
```

Then, from the harness folder (`mlx_lm.server` shares port 8080 with `llama.cpp`, so `--runner mlx` is required for the harness to send the MLX model name):

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/qwen-4-35b.json --runner mlx
```

The MLX repositories are under `runners.mlx` in each model file; `null` means none that stock `mlx_lm` loads.
