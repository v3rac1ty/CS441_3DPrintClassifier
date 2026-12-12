# find the print bed in a frame so every camera can be cropped (or warped) to look more alike
#   1. Grounding DINO (open-vocabulary detector) gets a box for "print bed" style prompts
#   2. SAM 2 turns that box into a pixel mask of the bed
#   3. if the whole bed is in view, fit its 4 corners so it could be warped to one fixed view
# also has the preprocessing helpers used by preprocess_experiment.py (crop, warp, first-frame difference).
# running this file finds the bed on frame 0 of every Bambu/YouTube print (the camera doesn't move during a
# print, so one frame is enough) and on every Masamsa image -> DATA/plates.json
# usage: python src/plate_finder.py
import json
import numpy as np
import cv2
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model
from config import DATA, FRAMES
from data import frame_table, frame_split

DEV = "cuda"
GD_ID = "IDEA-Research/grounding-dino-tiny"
SAM_ID = "facebook/sam2.1-hiera-small"
PROMPTS = ["print bed.", "build plate.", "flat bed surface of a 3d printer."]   # one prompt alone kept picking the toolhead
PLATES = DATA / "plates.json"


class PlateFinder:
    def __init__(self):
        self.gp = AutoProcessor.from_pretrained(GD_ID)
        self.gm = AutoModelForZeroShotObjectDetection.from_pretrained(GD_ID).to(DEV).eval()
        self.sp = Sam2Processor.from_pretrained(SAM_ID)
        self.sm = Sam2Model.from_pretrained(SAM_ID).to(DEV).eval()

    @torch.no_grad()
    def boxes(self, img, thr=0.2):
        """every box Grounding DINO finds for any of the prompts, as (box, score)"""
        W, H = img.size
        out = []
        for pr in PROMPTS:
            inp = self.gp(images=img, text=pr, return_tensors="pt").to(DEV)
            r = self.gp.post_process_grounded_object_detection(self.gm(**inp), inp.input_ids, threshold=thr,
                                                               text_threshold=thr, target_sizes=[(H, W)])[0]
            out += [(b.tolist(), float(s)) for b, s in zip(r["boxes"], r["scores"])]
        return out

    @torch.no_grad()
    def __call__(self, img):
        W, H = img.size
        cands = []
        for b, s in self.boxes(img):
            area = (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
            cy = (b[1] + b[3]) / 2 / H
            if area < 0.08 or area > 0.97 or cy < 0.35:   # beds are big and sit in the lower part of the frame
                continue
            cands.append((s * np.sqrt(area), b, s))      # prefer confident AND big boxes
        if not cands:
            return None
        _, box, score = max(cands)
        si = self.sp(images=img, input_boxes=[[box]], return_tensors="pt").to(DEV)
        out = self.sm(**si, multimask_output=False)
        mask = self.sp.post_process_masks(out.pred_masks.cpu(), si["original_sizes"])[0][0, 0].numpy().astype(np.uint8)
        return {"box": box, "score": score, "quad": good_quad(fit_quad(mask), mask, W, H), "mask_frac": float(mask.mean())}


def fit_quad(mask):
    """4 corners (top-left, top-right, bottom-right, bottom-left) of the mask, or None if it isn't roughly 4-sided"""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.1, 19):   # simplify the outline more and more until it has 4 points
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            break
    else:
        return None
    p = ap[:, 0, :].astype(float)
    s, d = p.sum(1), p[:, 1] - p[:, 0]
    return [p[s.argmin()].tolist(), p[d.argmin()].tolist(), p[s.argmax()].tolist(), p[d.argmax()].tolist()]


def good_quad(q, mask, W, H):
    """only trust the corners if the bed is fully in view (not cut off by the frame edge), big enough, and convex"""
    if q is None:
        return None
    border = np.r_[mask[:3].ravel(), mask[-3:].ravel(), mask[:, :3].ravel(), mask[:, -3:].ravel()].mean()
    q = np.array(q, dtype=np.float32)
    area = cv2.contourArea(q) / (W * H)
    sides = np.linalg.norm(q - np.roll(q, 1, 0), axis=1)
    if border > 0.05 or area < 0.05 or sides.min() < 0.15 * sides.max() or not cv2.isContourConvex(q):
        return None
    return q.tolist()


# ---------- preprocessing ----------
def crop(img, info):
    """bed box widened 10% on each side, 35% extra on top (tall parts and the nozzle stick up above the bed), 5% below"""
    if info is None:
        return img
    W, H = img.size
    x0, y0, x1, y1 = info["box"]
    w, h = x1 - x0, y1 - y0
    return img.crop((max(0, x0 - .1 * w), max(0, y0 - .35 * h), min(W, x1 + .1 * w), min(H, y1 + .05 * h)))


CANON = np.float32([[64, 150], [256, 150], [304, 304], [16, 304]])   # every bed lands on this trapezoid in a 320x320 image


def warp(img, info):
    """perspective-warp so the bed's 4 corners land on the same trapezoid for every camera; falls back to crop"""
    if info is None or info["quad"] is None:
        return crop(img, info)
    M = cv2.getPerspectiveTransform(np.float32(info["quad"]), CANON)
    return Image.fromarray(cv2.warpPerspective(np.asarray(img), M, (320, 320), borderValue=(128, 128, 128)))


def diff_mask(img, ref, thr=30):
    """keep only the pixels that changed since the first (empty bed) frame of the print, grey out the rest"""
    a = np.asarray(img).astype(np.float32)
    b = np.asarray(ref.resize(img.size)).astype(np.float32)
    b = b * (a.mean() / max(b.mean(), 1))   # cancel overall brightness changes
    d = np.abs(cv2.GaussianBlur(a, (7, 7), 0) - cv2.GaussianBlur(b, (7, 7), 0)).max(2)
    m = (d > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # drop single noisy pixels
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))                         # grow a little so thin strands survive
    return Image.fromarray(np.where(m[..., None] > 0, a, 128).astype(np.uint8))


def main():
    pf = PlateFinder()
    jobs = {}
    for split in ("train", "test"):
        prints, _ = frame_table(split)
        for p in prints.print_id:
            jobs[f"{split}/{p}"] = FRAMES / frame_split(split) / p / "0000.jpg"
    for f in pd.read_csv(DATA / "masamsa_bin" / "index.csv").file:
        jobs[f"masamsa/{f}"] = DATA / "masamsa_bin" / f
    out = {}
    for i, (k, path) in enumerate(jobs.items()):
        im = Image.open(path).convert("RGB")
        r = pf(im)
        out[k] = None if r is None else {**r, "size": im.size}
        if i % 300 == 0:
            print(i, "/", len(jobs), flush=True)
    json.dump(out, open(PLATES, "w"))
    for grp in ("train", "test", "masamsa"):
        v = [x for k, x in out.items() if k.startswith(grp + "/")]
        print(grp, len(v), "images | bed box found", sum(x is not None for x in v),
              "| full bed in view (4 corners)", sum(x is not None and x["quad"] is not None for x in v))


if __name__ == "__main__":
    main()
