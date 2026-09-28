"""Image -> tag prompt (WD eva02-large v3) for Stable Diffusion."""
import csv
import json
import os
import site
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = Path(__file__).parent / "model"

# UI language: set "lang" in lang.json ("en" or "es").
LANG = json.loads((Path(__file__).parent / "lang.json").read_text(encoding="utf-8"))
T = LANG[LANG["lang"]]

# CUDA/cuDNN DLLs from the venv's nvidia-* packages. cuDNN loads its sub-libraries
# (e.g. cudnn_engines_tensor_ir64_9.dll) via PATH, so preload_dlls() alone is not enough.
os.environ["PATH"] = os.pathsep.join(
    [str(p) for sp in site.getsitepackages() for p in Path(sp, "nvidia").glob("*/bin")] + [os.environ["PATH"]])
ort.preload_dlls()
session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"),
                               providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
SIZE = session.get_inputs()[0].shape[1]  # 448

with open(MODEL_DIR / "selected_tags.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
NAMES = [r["name"] for r in rows]
CATEGORY = np.array([int(r["category"]) for r in rows])  # 9 = rating, 0 = general, 4 = character
KAOMOJI = {"0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9",
           ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||"}


def preprocess(img: Image.Image) -> np.ndarray:
    # Same as upstream: white background for transparency, white-padded square, BGR float32 0-255.
    canvas = Image.new("RGBA", img.size, "WHITE")
    canvas.alpha_composite(img.convert("RGBA"))
    img = canvas.convert("RGB")
    side = max(img.size)
    square = Image.new("RGB", (side, side), "WHITE")
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    square = square.resize((SIZE, SIZE), Image.BOX if side > SIZE else Image.LANCZOS)
    return np.asarray(square, dtype=np.float32)[None, :, :, ::-1]


def fmt(tag: str) -> str:
    # SD prompt format: spaces instead of "_" and escaped parentheses.
    if tag not in KAOMOJI:
        tag = tag.replace("_", " ")
    return tag.replace("(", r"\(").replace(")", r"\)")


def tag(img, general_th, character_th):
    if img is None:
        return ""
    probs = session.run(None, {session.get_inputs()[0].name: preprocess(img)})[0][0]
    keep = ((CATEGORY == 0) & (probs >= general_th)) | ((CATEGORY == 4) & (probs >= character_th))
    chars = [fmt(NAMES[i]) for i in np.flatnonzero(keep & (CATEGORY == 4))]
    general = [fmt(NAMES[i]) for i in np.flatnonzero(keep & (CATEGORY == 0))]
    return ", ".join(chars + general)  # characters first, then general tags (CSV order)


THEME = gr.themes.Base(primary_hue="indigo", neutral_hue="slate", font=gr.themes.GoogleFont("Inter")).set(
    # Plain labels instead of the default colored badges.
    block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
    block_label_border_width="0", block_label_text_color="*neutral_500",
    block_label_text_color_dark="*neutral_400", block_label_text_weight="500",
    block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
    block_title_text_color="*neutral_600", block_title_text_color_dark="*neutral_300",
    block_title_text_weight="500", block_title_padding="0",
)
CSS = """
.gradio-container {max-width: 1200px !important; margin: auto; padding-top: 2rem !important}
#header h1 {margin-bottom: .25rem}
#header p {opacity: .65; margin-top: 0}
#prompt textarea {font-family: ui-monospace, Consolas, monospace; font-size: .95rem; line-height: 1.6}
"""

with gr.Blocks(title=T["title"]) as demo:
    gr.Markdown(f"# {T['title']}\n{T['subtitle']}", elem_id="header")
    with gr.Row():
        with gr.Column(scale=5):
            img = gr.Image(type="pil", label=T["image"], sources=["upload", "clipboard"], height=520)
        with gr.Column(scale=6):
            out = gr.Textbox(label=T["prompt"], lines=12, max_lines=20, buttons=["copy"],
                             placeholder=T["placeholder"], elem_id="prompt")
            with gr.Group():
                general = gr.Slider(0.05, 1, 0.35, step=0.05, label=T["general"], info=T["general_info"])
                character = gr.Slider(0.05, 1, 0.85, step=0.05, label=T["character"], info=T["character_info"])
    # Sliders fire on release, not on every drag step: inference is slow on CPU.
    gr.on([img.change, general.release, character.release], tag, [img, general, character], out)

if __name__ == "__main__":
    print("Provider:", session.get_providers()[0])
    demo.launch(inbrowser=True, theme=THEME, css=CSS, footer_links=[])
