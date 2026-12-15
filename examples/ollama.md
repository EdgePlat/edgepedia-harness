# Ollama

Ollama defaults to a 4,096-token context window, too small for the up to three full articles the harness puts ahead of a question. Start the server with at least a 32,768-token context window (or raise Context Length to at least 32768 in the Ollama app settings):

```
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
```

Then pull Gemma 4 E4B; Ollama serves it at `http://127.0.0.1:11434/v1`:

```
ollama pull gemma4:e4b
```

Then, from the harness folder:

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/gemma-4-e4b.json --runner ollama
```

The Ollama names are under `runners.ollama`; DeepSeek V4.1 Flash 1214 and GLM 5.3 Flash have none.
