# CLIP (ViT-B/32) image embeddings for every frame + zero-shot failure scores from text prompts
# CLIP was trained on 400M image-text pairs, so its features are less tied to one camera/printer
# than ImageNet features, which matters because our training prints are all Bambu and the test
# prints come from many different printers.
# usage: python src/clip_embed.py train|test_prints
import sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from config import FRAMES, FEATS

dev = "cuda"
NAME = "openai/clip-vit-base-patch32"

# prompts: first group = normal, second group = failed. score = softmax prob mass on failed prompts
NORMAL_PROMPTS = [
    "a photo of a 3D printer printing a clean object on the build plate",
    "a 3D print in progress with neat layers",
    "an empty 3D printer build plate",
    "a finished 3D printed object on a print bed",
]
FAIL_PROMPTS = [
    "a failed 3D print with tangled spaghetti filament",
    "a 3D printer making a mess of loose plastic strings",
    "a 3D printed part that broke off the bed and fell over",
    "a big blob of melted plastic stuck on the 3D printer nozzle",
    "a 3D print with shifted layers",
]


def feats(out):
    # newer transformers versions return an output object instead of a plain tensor
    return out if torch.is_tensor(out) else out.pooler_output


@torch.no_grad()
def embed_files(paths, batch=256):
    """CLIP embeddings + zero-shot failure score for a list of image paths (used for the Masamsa images)"""
    model = CLIPModel.from_pretrained(NAME).to(dev).eval().half()
    proc = CLIPProcessor.from_pretrained(NAME)
    t = proc(text=NORMAL_PROMPTS + FAIL_PROMPTS, return_tensors="pt", padding=True).to(dev)
    txt = feats(model.get_text_features(**t)); txt = (txt / txt.norm(dim=-1, keepdim=True)).float().cpu().numpy()
    embs = []
    for i in range(0, len(paths), batch):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev).half()
        e = feats(model.get_image_features(pixel_values=x))
        embs.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy())
    E = np.concatenate(embs)
    logits = 100 * E @ txt.T
    P = np.exp(logits - logits.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return E, P[:, len(NORMAL_PROMPTS):].sum(1)


@torch.no_grad()
def main(split):
    model = CLIPModel.from_pretrained(NAME).to(dev).eval().half()
    proc = CLIPProcessor.from_pretrained(NAME)
    t = proc(text=NORMAL_PROMPTS + FAIL_PROMPTS, return_tensors="pt", padding=True).to(dev)
    txt = feats(model.get_text_features(**t))
    txt = txt / txt.norm(dim=-1, keepdim=True)
    np.save(FEATS / "clip_text.npy", txt.float().cpu().numpy())
    out_dir = FEATS / f"clip_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = [d for d in sorted((FRAMES / split).iterdir())
            if (d / "frames.csv").exists() and (d / "frames.csv").stat().st_size > 40]
    for d in dirs:
        out = out_dir / f"{d.name}.npz"
        if out.exists():
            continue
        files = pd.read_csv(d / "frames.csv")["file"]
        embs = []
        for i in range(0, len(files), 256):
            ims = [Image.open(d / f).convert("RGB") for f in files[i:i + 256]]
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev).half()
            e = feats(model.get_image_features(pixel_values=x))
            embs.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy())
        E = np.concatenate(embs)
        logits = 100 * E @ txt.float().cpu().numpy().T
        P = np.exp(logits - logits.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        zs = P[:, len(NORMAL_PROMPTS):].sum(1)
        np.savez_compressed(out, emb=E, zeroshot=zs)
    print(split, len(dirs), "prints embedded with CLIP")


if __name__ == "__main__":
    main(sys.argv[1])
