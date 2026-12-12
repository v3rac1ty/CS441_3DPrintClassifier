# can preprocessing make different cameras look alike? (done after the main results, analysis only)
# input variants:
#   raw      - frames as they are (re-trains the round 2 models, so it's a fair paired comparison)
#   crop     - crop to the bed found by plate_finder.py
#   warp     - warp the bed to one fixed view (falls back to crop when the whole bed isn't visible, which is almost
#              always: only 3 of 37 test prints have all 4 corners in view, so I didn't run this one)
#   diff     - grey out everything that hasn't changed since the print's first (empty bed) frame
#   diffcrop - diff, then crop
# diff only works on videos (Masamsa images are single stills with no empty-bed frame), so for diff/diffcrop only
# the models that don't train on Masamsa are run: CLIP zero-shot and the CLIP probe trained on the Bambu prints.
# for raw/crop the Masamsa models are re-trained on preprocessed Masamsa images with the same recipes as train_masamsa.py.
# everything is scored like the main models (smoothing + pause rule picked on Bambu prints), and each model is
# compared to the same model on raw frames with the paired print bootstrap.
# results -> results/extras/preprocess_variants.csv (big intermediate files -> DATA/preprocess)
# usage: python src/plate_finder.py   (once, finds the beds)
#        python src/preprocess_experiment.py raw crop diff diffcrop
import sys
import json
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from config import FRAMES, DATA, RESULTS
from data import frame_table, frame_split
import finetune as FT
import train_masamsa as TM
from analysis import bootstrap_ap
import plate_finder as PF

OUT = DATA / "preprocess"
MB0 = DATA / "masamsa_bin"
CLIP_TF = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                     T.Normalize([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])])   # CLIP's own normalization


def prep(img, info, variant, ref=None):
    if variant == "raw":
        return img
    if variant == "crop":
        return PF.crop(img, info)
    if variant == "warp":
        return PF.warp(img, info)
    if variant == "diff":
        return PF.diff_mask(img, ref)
    if variant == "diffcrop":
        return PF.crop(PF.diff_mask(img, ref), info)


class FrameDS(torch.utils.data.Dataset):
    """every frame of every print, preprocessed. returns (CLIP tensor, ResNet tensor)"""
    def __init__(self, split, ft, variant, plates):
        self.folder = FRAMES / frame_split(split)
        self.split, self.variant, self.plates = split, variant, plates
        self.items = list(zip(ft.print_id, ft.idx))
        self.refs = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, k = self.items[i]
        img = Image.open(self.folder / p / f"{k:04d}.jpg").convert("RGB")
        ref = None
        if self.variant.startswith("diff"):
            if p not in self.refs:
                self.refs = {p: Image.open(self.folder / p / "0000.jpg").convert("RGB")}   # only keep one print's ref
            ref = self.refs[p]
        x = prep(img, self.plates.get(f"{self.split}/{p}"), self.variant, ref)
        return CLIP_TF(x), FT.eval_tf(x)


class StillDS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return CLIP_TF(Image.open(self.paths[i]).convert("RGB")), 0


def clip_model():
    from transformers import CLIPModel, CLIPProcessor
    from clip_embed import NAME, NORMAL_PROMPTS, FAIL_PROMPTS, feats
    m = CLIPModel.from_pretrained(NAME).to("cuda").eval().half()
    t = CLIPProcessor.from_pretrained(NAME)(text=NORMAL_PROMPTS + FAIL_PROMPTS, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        txt = feats(m.get_text_features(**t))
        txt = (txt / txt.norm(dim=-1, keepdim=True)).float()
    return m, txt, len(NORMAL_PROMPTS), feats


@torch.no_grad()
def run_pass(ds, clip, resnet=None):
    """one pass over a dataset: CLIP embeddings + zero-shot score (+ ResNet p(failure) if a ResNet is given)"""
    m, txt, n_norm, feats = clip
    E, Z, R = [], [], []
    for xc, xr in torch.utils.data.DataLoader(ds, batch_size=256, num_workers=6):
        e = feats(m.get_image_features(pixel_values=xc.cuda().half())).float()
        e = e / e.norm(dim=-1, keepdim=True)
        E.append(e.cpu().numpy())
        Z.append(torch.softmax(100 * e @ txt.T, 1)[:, n_norm:].sum(1).cpu().numpy())
        if resnet is not None:
            with torch.autocast("cuda", dtype=torch.float16):
                R.append(torch.softmax(resnet(xr.cuda()).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(E), np.concatenate(Z), (np.concatenate(R) if R else None)


def bambu_probe(Xb, yb, gb, Xt):
    """CLIP probe trained on the Bambu prints only (like clip_probe in experiments.py): C by grouped 5-fold OOF AP"""
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        oof = np.zeros(len(yb))
        for tr, va in GroupKFold(5).split(Xb, yb, gb):
            oof[va] = TM.fit_lr(Xb[tr], yb[tr], C)(Xb[va])
        ap = average_precision_score(yb, oof)
        if best is None or ap > best[0]:
            best = (ap, C, oof)
    ap, C, oof = best
    return oof, TM.fit_lr(Xb, yb, C)(Xt), ap


def masamsa_models(idx, Xm, Xb, yb, gb, Xt):
    """the CLIP probe on Masamsa, the probe on Masamsa + Bambu, and the ensemble, same recipes as train_masamsa.py"""
    ym = idx.label.values
    is_tr, is_va = (idx.split == "train").values, (idx.split == "val").values
    P = {}
    best = max((average_precision_score(ym[is_va], TM.fit_lr(Xm[is_tr], ym[is_tr], C)(Xm[is_va])), C) for C in (0.001, 0.01, 0.1, 1.0))
    f = TM.fit_lr(Xm[is_tr], ym[is_tr], best[1])
    P["clip_probe_masamsa"] = (f(Xb), f(Xt), best[0])
    # Masamsa + all Bambu failure frames + 5% of Bambu normal frames
    rng = np.random.default_rng(0)
    best = None
    for C in (0.001, 0.01, 0.1):
        sub = np.where((yb == 1) | (rng.random(len(yb)) < 0.05))[0]
        ap = average_precision_score(ym[is_va], TM.fit_lr(np.vstack([Xm[is_tr], Xb[sub]]), np.r_[ym[is_tr], yb[sub]], C)(Xm[is_va]))
        if best is None or ap > best[0]:
            best = (ap, C)
    ap, C = best
    p_oof = np.zeros(len(yb))   # out-of-fold on the Bambu prints, for picking the pause rule
    for tr_i, va_i in GroupKFold(5).split(Xb, yb, gb):
        sub = tr_i[(yb[tr_i] == 1) | (rng.random(len(tr_i)) < 0.05)]
        p_oof[va_i] = TM.fit_lr(np.vstack([Xm[is_tr], Xb[sub]]), np.r_[ym[is_tr], yb[sub]], C)(Xb[va_i])
    sub = np.where((yb == 1) | (rng.random(len(yb)) < 0.05))[0]
    f = TM.fit_lr(np.vstack([Xm[is_tr], Xb[sub]]), np.r_[ym[is_tr], yb[sub]], C)
    P["clip_probe_masamsa_bambu"] = (p_oof, f(Xt), ap)
    return P


def run_variant(v, plates, clip, idx, tr_prints, tr_ft, te_prints, te_ft):
    yb, gb = (tr_ft.y.values > 0).astype(int), tr_ft.group.values
    P, resnet = {}, None
    if not v.startswith("diff"):
        # write the preprocessed Masamsa images once (the ResNet fine-tune reads image files)
        MBv = OUT / f"masamsa_{v}"
        for f in idx.file:
            dst = MBv / f
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                prep(Image.open(MB0 / f).convert("RGB"), plates.get(f"masamsa/{f}"), v).save(dst, quality=92)
        Em, Zm, _ = run_pass(StillDS([MBv / f for f in idx.file]), clip)
        Xm = np.hstack([Em, Zm[:, None]])
        # ResNet-18 fine-tuned on these images, same recipe as m_ft_resnet (lr picked on Masamsa val AP)
        TM.MB = MBv
        best = None
        for lr in (1e-4, 3e-4):
            model, ap, _ = TM.finetune_masamsa(idx, lr)
            if best is None or ap > best[1]:
                best = (model, ap)
        resnet, r_val = best
        resnet.eval()
        TM.MB = MB0
    Eb, Zb, Rb = run_pass(FrameDS("train", tr_ft, v, plates), clip, resnet)
    Et, Zt, Rt = run_pass(FrameDS("test", te_ft, v, plates), clip, resnet)
    Xb, Xt = np.hstack([Eb, Zb[:, None]]), np.hstack([Et, Zt[:, None]])

    P["clip_zeroshot"] = (Zb, Zt, np.nan)
    P["clip_probe_bambu_only"] = bambu_probe(Xb, yb, gb, Xt)
    if resnet is not None:
        P["resnet18_masamsa"] = (Rb, Rt, r_val)
        P.update(masamsa_models(idx, Xm, Xb, yb, gb, Xt))
        pc, pt, ap = P["clip_probe_masamsa_bambu"]
        P["ensemble"] = ((pc + Zb) / 2, (pt + Zt) / 2, ap)

    res = {}
    for name, (pc, pt, vap) in P.items():
        row = TM.evaluate(f"{v}:{name}", {}, pc, tr_prints, tr_ft.y.values, pt, te_prints, te_ft, vap, save=False, verbose=False)
        win = json.loads(row["hp"])["win"]
        res[name] = {"test_AP": float(row["test_AP"]),
                     "detected": int(round(row["test_detect_rate"] * row["test_n_failed"])),
                     "false_alarms": int(round(row["test_false_alarm_rate_normal"] * (row["test_n_prints"] - row["test_n_failed"]))),
                     "win": int(win)}
        np.save(OUT / f"smooth_{v}_{name}.npy", TM.smooth(pt, te_prints, win))   # smoothed test scores for the bootstrap
    json.dump(res, open(OUT / f"res_{v}.json", "w"), indent=1)
    print(v, json.dumps(res), flush=True)
    del resnet
    torch.cuda.empty_cache()


def compare(variants, te_ft):
    """AP with print-bootstrap CIs, and a paired p-value for each model vs the same model on raw frames"""
    rows = []
    for v in variants:
        for name, r in json.load(open(OUT / f"res_{v}.json")).items():
            rows.append({"variant": v, "model": name, **{k: r[k] for k in ("test_AP", "detected", "false_alarms")}})
    df = pd.DataFrame(rows)
    keys = [f"{v}:{m}" for v, m in zip(df.variant, df.model)]
    P = {k: np.load(OUT / f"smooth_{k.replace(':', '_')}.npy") for k in keys}
    ci, pair = bootstrap_ap(te_ft.y.values, te_ft.group.values, P)
    ci = ci.set_index("model")
    df["AP_lo"], df["AP_hi"] = ci.loc[keys, "AP_lo"].values, ci.loc[keys, "AP_hi"].values
    vs_raw = {}
    for r in pair.itertuples():
        (va, ma), (vb, mb) = r.model_a.split(":"), r.model_b.split(":")
        if ma == mb and "raw" in (va, vb):
            other, sign = (vb, -1) if va == "raw" else (va, 1)   # diff is always (other - raw)
            vs_raw[(other, ma)] = (sign * r.AP_diff, r.p_value)
    df["AP_diff_vs_raw"] = [vs_raw.get((v, m), (np.nan, np.nan))[0] for v, m in zip(df.variant, df.model)]
    df["p_vs_raw"] = [vs_raw.get((v, m), (np.nan, np.nan))[1] for v, m in zip(df.variant, df.model)]
    df = df.sort_values(["model", "variant"])
    (RESULTS / "extras").mkdir(exist_ok=True)
    df.to_csv(RESULTS / "extras" / "preprocess_variants.csv", index=False)
    print(df.round(3).to_string(index=False))


def main():
    variants = sys.argv[1:] or ["raw", "crop", "diff", "diffcrop"]
    OUT.mkdir(exist_ok=True)
    plates = json.load(open(PF.PLATES))
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    idx, _ = TM.masamsa_feats()   # same leak filter as the other Masamsa models
    clip = None
    for v in variants:
        if (OUT / f"res_{v}.json").exists():   # already done, skip (delete the file to re-run)
            continue
        clip = clip or clip_model()
        run_variant(v, plates, clip, idx, tr_prints, tr_ft, te_prints, te_ft)
    compare(variants if "raw" in variants else ["raw"] + variants, te_ft)


if __name__ == "__main__":
    main()
