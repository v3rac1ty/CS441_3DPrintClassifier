# pulls frames out of every video and saves them as small jpgs
# timelapses are already ~1 frame per layer, so we just sample them evenly
# usage: python src/extract_frames.py [train|test]
import sys
import cv2
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from config import RAW_TRAIN, RAW_TEST, FRAMES, FRAME_SHORT_SIDE, MAX_FRAMES_PER_PRINT


def resize_short(img, short=FRAME_SHORT_SIDE):
    h, w = img.shape[:2]
    s = short / min(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def extract(args):
    video, out_dir, max_frames = args
    out_dir = Path(out_dir)
    if (out_dir / "frames.csv").exists():
        return out_dir.name, "skip"
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if n <= 0:
        return out_dir.name, "unreadable"
    # pick evenly spaced frame indices (all of them if the video is short)
    if n <= max_frames:
        keep = list(range(n))
    else:
        keep = sorted(set(round(i * (n - 1) / (max_frames - 1)) for i in range(max_frames)))
    keep_set = set(keep)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, i = [], 0
    # reading sequentially is way faster than seeking for most codecs
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in keep_set:
            name = f"{len(rows):04d}.jpg"
            cv2.imwrite(str(out_dir / name), resize_short(frame), [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows.append({"idx": len(rows), "orig_frame": i, "file": name})
        i += 1
    cap.release()
    pd.DataFrame(rows).assign(n_orig=n, fps=fps).to_csv(out_dir / "frames.csv", index=False)
    return out_dir.name, f"{len(rows)} frames (of {n})"


def main(split):
    if split == "train":
        vids = sorted((RAW_TRAIN / "train" / "timelapses").rglob("*.mp4")) + \
               sorted((RAW_TRAIN / "train" / "timelapses").rglob("*.avi"))
        # print id = contributor__filestem so it's unique
        jobs = [(v, FRAMES / "train" / f"{v.parent.name}__{v.stem}", MAX_FRAMES_PER_PRINT) for v in vids]
    else:
        vids = sorted(RAW_TEST.glob("*.mp4"))
        # test videos get a denser sampling since some hold several prints (compilations)
        jobs = [(v, FRAMES / "test" / v.stem, 1200) for v in vids]
    print(len(jobs), "videos")
    with ProcessPoolExecutor(8) as ex:
        for name, msg in ex.map(extract, jobs):
            print(name, msg)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "train")
