# runs every frame through an ImageNet-pretrained ResNet-18 (frozen) and saves the 512-d features
# these are used for the linear probe and the temporal (multi-frame) probe
# usage: python src/cnn_embed.py train|test_prints
import sys
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from config import FRAMES, FEATS

dev = "cuda" if torch.cuda.is_available() else "cpu"

# same preprocessing as imagenet: center square crop -> 224
tf = torchvision.transforms.Compose([
    torchvision.transforms.Resize(224),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_backbone():
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = torch.nn.Identity()   # chop off the classifier, keep the 512-d pooled features
    return m.eval().to(dev)


@torch.no_grad()
def main(split):
    model = get_backbone()
    out_dir = FEATS / f"cnn_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # skip videos opencv couldn't decode (empty frames.csv)
    dirs = [d for d in sorted((FRAMES / split).iterdir())
            if (d / "frames.csv").exists() and (d / "frames.csv").stat().st_size > 40]
    for d in dirs:
        out = out_dir / f"{d.name}.npz"
        if out.exists():
            continue
        files = pd.read_csv(d / "frames.csv")["file"]
        embs = []
        for i in range(0, len(files), 128):
            x = torch.stack([tf(Image.open(d / f).convert("RGB")) for f in files[i:i + 128]]).to(dev)
            with torch.autocast(dev, dtype=torch.float16):
                embs.append(model(x).float().cpu().numpy())
        np.savez_compressed(out, emb=np.concatenate(embs))
    print(split, len(dirs), "prints embedded")


if __name__ == "__main__":
    main(sys.argv[1])
