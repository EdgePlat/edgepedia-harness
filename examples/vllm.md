# vLLM

Serve GLM 5.3 Flash with its tool-call and reasoning parsers (port 8000). GLM 5.3 Flash is a large multi-GPU model in full precision, so add `--tensor-parallel-size N` to match your GPUs:

```
vllm serve zai-org/GLM-5.3-Flash --tensor-parallel-size 4 --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47
```

Then, from the harness folder:

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/glm-5.3-flash.json --runner vllm
```

For a single GPU, `google/gemma-4-E4B-it` (`models/gemma-4-e4b.json`) or `thinkingmachines/Inkling-2-Mini` (`models/inkling-2-mini.json`) fits without tensor parallelism.

vLLM serves the repository under `weights.huggingface` in each model file; each model needs the tool-call parser vLLM's documentation names for it.
