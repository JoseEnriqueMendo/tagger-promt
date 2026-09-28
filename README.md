# Tagger → Stable Diffusion prompt

Drop an image, get a comma-separated tag prompt ready for Stable Diffusion. Runs locally with the [WD eva02-large v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) ONNX tagger.

## Example

![demo](demo.jpg)

```
solo, looking at viewer, smile, open mouth, blue eyes, upper body, yellow eyes, no humans, heterochromia, animal, pink background, cat, animal focus, sparkling eyes, whiskers, grey fur
```

(General threshold 0.35, character threshold 0.85.)

## Requirements

- Windows 10/11
- Python 3.10+
- NVIDIA GPU with CUDA 12 driver (optional: falls back to CPU)
- `model/model.onnx` and `model/selected_tags.csv` from [SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/tree/main)

## Install

```powershell
py -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Double-click `start.bat`, or:

```powershell
venv\Scripts\python.exe app.py
```

The browser opens automatically. Upload an image and copy the prompt.

- **General threshold**: lower = more tags.
- **Character threshold**: minimum confidence for character names.

## Language

Set `"lang"` in `lang.json` to `"en"` or `"es"`. To add a language, copy a block and give it a new key.
