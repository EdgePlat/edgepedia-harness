# LM Studio

Download Inkling 2 Mini first (`-y` accepts the default quantization instead of prompting interactively):

```
lms get thinkingmachines/inkling-2-mini -y
```

Load it with a 32,768-token context window (LM Studio's 4K default is too small for the up to three full articles the harness puts ahead of a question) and the model identifier the harness asks for, then start the local server (port 1234):

```
lms load thinkingmachines/inkling-2-mini --context-length 32768 --identifier thinkingmachines/inkling-2-mini
lms server start
```

Then, from the harness folder:

```
python3 -m edgepedia ask "Who was Tewodros II?" --model models/inkling-2-mini.json --runner lm-studio
```

The LM Studio names are under `runners.lm_studio`; DeepSeek V4.1 Flash 1214 and GLM 5.3 Flash have none.
