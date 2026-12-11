# fine-tunes an ImageNet ResNet-18 on the frames (main deep approach)
# the TA was worried a full ResNet would overfit with so few failures, so we also try a
# truncated version that stops after layer2 or layer3 (fewer params, lower-level features)
# validation = 20% of training prints held out (split by print), used for early stopping + lr choice
# usage: python src/finetune.py
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T
from PIL import Image
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from data import frame_table, frame_split
from metrics import best_alarm_rule, print_level, summarize_prints, frame_level
from config import FRAMES, RESULTS, CKPT

dev = "cuda"
torch.manual_seed(0); np.random.seed(0)

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.8, 1.25)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.4, 0.4, 0.4, 0.05), T.RandomGrayscale(0.1), T.ToTensor(), norm])
eval_tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), norm])


class Frames(torch.utils.data.Dataset):
    def __init__(self, split, ft, tf):
        self.root = FRAMES / frame_split(split)
        self.items = list(zip(ft.print_id, ft.idx, ft.y))
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, idx, y = self.items[i]
        return self.tf(Image.open(self.root / p / f"{idx:04d}.jpg").convert("RGB")), y


def build(depth):
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    if depth == "full":
        m.fc = nn.Linear(512, 5)
        return m
    # truncated: keep stem + layer1..layerK, then global pool + linear head
    layers = [m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2]
    ch = 128
    if depth == "layer3":
        layers.append(m.layer3); ch = 256
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(ch, 5))


@torch.no_grad()
def predict(model, ds):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=6)
    P = []
    for x, _ in dl:
        with torch.autocast(dev, dtype=torch.float16):
            P.append(torch.softmax(model(x.to(dev)).float(), 1).cpu().numpy())
    P = np.concatenate(P)
    return 1 - P[:, 0], 1 + P[:, 1:].argmax(1)


def train_one(depth, lr, tr_ft, va_ft, epochs=6, samples_per_epoch=12000):
    model = build(depth).to(dev)
    y = tr_ft.y.values
    # balanced sampler: failure frames are rare so draw them ~as often as normal frames
    w = np.where(y > 0, 1.0 / max((y > 0).sum(), 1), 1.0 / (y == 0).sum())
    sampler = torch.utils.data.WeightedRandomSampler(w, samples_per_epoch, replacement=True)
    dl = torch.utils.data.DataLoader(Frames("train", tr_ft, train_tf), batch_size=64, sampler=sampler,
                                     num_workers=6, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler()
    va_ds = Frames("train", va_ft, eval_tf)
    best = (-1, None, 0)
    for ep in range(epochs):
        model.train()
        for x, yy in dl:
            x, yy = x.to(dev), yy.to(dev)
            with torch.autocast(dev, dtype=torch.float16):
                loss = nn.functional.cross_entropy(model(x), yy, label_smoothing=0.05)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        p, _ = predict(model, va_ds)
        ap = average_precision_score(va_ft.y > 0, p)
        print(f"  {depth} lr={lr} epoch {ep + 1}: val AP={ap:.3f}", flush=True)
        if ap > best[0]:
            best = (ap, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[1])
    return model, best[0], best[2]


def split_by_print(arr, prints):
    out, s = [], 0
    for n in prints["n_frames"]:
        out.append(arr[s:s + n]); s += n
    return out


def main():
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    # hold out 20% of training prints for validation (stratified-ish: retry until it has failures)
    for seed in range(50):
        gss = GroupShuffleSplit(1, test_size=0.2, random_state=seed)
        tr_i, va_i = next(gss.split(tr_ft, groups=tr_ft.group))
        if (tr_ft.y.values[va_i] > 0).sum() > 0 and (tr_ft.y.values[tr_i] > 0).sum() > 0:
            break
    a_ft, v_ft = tr_ft.iloc[tr_i].reset_index(drop=True), tr_ft.iloc[va_i].reset_index(drop=True)
    v_prints = tr_prints[tr_prints.index.isin(v_ft.group.unique())].reset_index(drop=True)
    # v_ft must follow v_prints order for split_by_print
    v_ft = pd.concat([v_ft[v_ft.group == g] for g in sorted(v_ft.group.unique())], ignore_index=True)

    rows, val_rows, per_print = [], [], []
    preds = {}
    for depth in ["layer2", "layer3", "full"]:
        best = None
        for lr in [1e-4, 3e-4]:
            model, ap, ep = train_one(depth, lr, a_ft, v_ft)
            val_rows.append({"model": f"ft_{depth}", "lr": lr, "best_epoch": ep, "val_AP": ap})
            if best is None or ap > best[1]:
                best = (model, ap, lr, ep)
            else:
                del model
        model, ap, lr, ep = best
        torch.save(model.state_dict(), CKPT / f"ft_{depth}.pt")
        p_va, _ = predict(model, Frames("train", v_ft, eval_tf))
        thr, m, met = best_alarm_rule(v_prints, split_by_print(p_va, v_prints))
        val_print = summarize_prints(print_level(v_prints, split_by_print(p_va, v_prints), thr, m))
        p_te, t_te = predict(model, Frames("test", te_ft, eval_tf))
        fl = frame_level(te_ft.y.values, p_te, t_te, thr)
        pl_rows = print_level(te_prints, split_by_print(p_te, te_prints), thr, m)
        pl = summarize_prints(pl_rows)
        name = f"ft_{depth}"
        preds[name] = (p_te, t_te)
        per_print += [{"model": name, **r} for r in pl_rows]
        rows.append({"model": name, "hp": json.dumps({"lr": lr, "epochs": ep}), "thr": thr, "m": m, "fa_budget_met_on_val": met,
                     "val_AP": ap, "val_detect": val_print["detect_rate"], "val_fa_per_print": val_print["false_alarms_per_print"],
                     "test_AP": fl["AP"], "test_precision": fl["precision"], "test_recall": fl["recall"], "test_f1": fl["f1"],
                     **{f"test_{k}": v for k, v in pl.items()}})
        np.savetxt(RESULTS / f"confusion_{name}.csv", fl["confusion"], fmt="%d", delimiter=",")
        print(rows[-1], flush=True)
        del model; torch.cuda.empty_cache()

    out = RESULTS / "per_model"; out.mkdir(exist_ok=True)
    for name, (p, t) in preds.items():
        pd.DataFrame([r for r in rows if r["model"] == name]).to_csv(out / f"{name}_test.csv", index=False)
        pd.DataFrame([r for r in per_print if r["model"] == name]).to_csv(out / f"{name}_per_print.csv", index=False)
        pd.DataFrame([r for r in val_rows if r["model"] == name]).to_csv(out / f"{name}_validation.csv", index=False)
        np.savez(out / f"{name}_preds.npz", p=p, t=t, y=te_ft.y.values, group=te_ft.group.values)
    pd.DataFrame(val_rows).to_csv(RESULTS / "finetune_validation.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "finetune_test_results.csv", index=False)
    pd.DataFrame(per_print).to_csv(RESULTS / "finetune_test_per_print.csv", index=False)
    np.savez(RESULTS / "finetune_frame_preds.npz", **{f"{k}_p": v[0] for k, v in preds.items()},
             **{f"{k}_t": v[1] for k, v in preds.items()})


if __name__ == "__main__":
    main()
