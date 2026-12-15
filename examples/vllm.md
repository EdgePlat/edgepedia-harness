# vLLM

Serve GLM 5.3 Flash with its tool-call and reasoning parsers (port 8000). `zai-org/GLM-5.3-Flash` ships in native FP8 (~328 GB of weights, requiring ~386 GB of GPU memory across cards), so set `--tensor-parallel-size` to match your GPUs (for example, `4` on 141 GB+ GPUs or `8` on 80 GB GPUs):

```
vllm serve zai-org/GLM-5.3-Flash --tensor-parallel-size 4 --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47
```

Then, from the harness folder:

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/glm-5.3-flash.json --runner vllm
```

For a single GPU, `google/gemma-4-E4B-it` (`models/gemma-4-e4b.json`) or `thinkingmachines/Inkling-2-Mini` (`models/inkling-2-mini.json`, native NVFP4 weights requiring NVFP4-capable hardware) fits without tensor parallelism.

Set `--max-model-len` to at least `32768` (enough for up to three full articles and the reply) when GPU memory is tight; these models have 131K–1M native context defaults that can otherwise exhaust KV-cache memory on startup.

vLLM serves the repository under `weights.huggingface` in each model file; each model needs the tool-call parser vLLM's documentation names for it.
