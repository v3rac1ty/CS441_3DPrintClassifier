# what kinds of failures are actually in the Masamsa data?
# Masamsa only labels images as normal / failure. its metadata says it was built from Javiai/failures-3D-print
# (73 images, boxes for "spaghetti" or a generic "error") and a Roboflow set whose classes are spaghetti,
# stringing and zits. neither has my failure types (bed detachment, layer shift, nozzle blob), so I sorted
# every Masamsa failure scene myself from contact sheets (one image per scene) into:
#   spaghetti, first_layer_failure (strands dragged across the bed), stringing, loose_debris (a loose curl of
#   filament on the bed in close-up shots), unclear
# and also wrote down which source video each scene seems to come from.
# labels: labels/masamsa_failure_types.csv. output: results/extras/masamsa_failure_types.csv
# usage: python src/masamsa_types.py
import pandas as pd
from config import LABELS, RESULTS
import train_masamsa as TM


def main():
    idx, _ = TM.masamsa_feats()   # same leak filter as the models, so these are the images actually used
    f = idx[idx.label == 1].merge(pd.read_csv(LABELS / "masamsa_failure_types.csv"), on="scene", how="left")
    assert f.failure_type.notna().all()
    rows = []
    for (split, t), g in f.groupby(["split", "failure_type"]):
        rows.append({"split": split, "failure_type": t, "scenes": g.scene.nunique(), "images": len(g)})
    by_type = pd.DataFrame(rows)
    by_video = f.groupby(["split", "source_video"]).agg(scenes=("scene", "nunique"), images=("file", "size")).reset_index()
    out = RESULTS / "extras"
    by_type.to_csv(out / "masamsa_failure_types.csv", index=False)
    by_video.to_csv(out / "masamsa_failure_videos.csv", index=False)
    print(by_type.pivot(index="failure_type", columns="split", values="images").fillna(0).astype(int))
    print(by_video.pivot(index="source_video", columns="split", values="images").fillna(0).astype(int))
    tr = f[f.split == "train"]
    print(f"train: {tr.scene.nunique()} failure scenes from {tr.source_video.nunique()} source videos; "
          f"{(tr.source_video == 'prusa_black').mean():.0%} of failure images from one Prusa timelapse")


if __name__ == "__main__":
    main()
