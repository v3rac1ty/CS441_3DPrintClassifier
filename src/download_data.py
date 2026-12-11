# downloads the training data (hugging face bambu timelapses) and the test videos (youtube)
# usage: python src/download_data.py [train|test|all]
import sys
import subprocess
import pandas as pd
from config import RAW_TRAIN, RAW_TEST, LABELS


def download_train():
    # only the timelapses folder (~3GB), not the 33GB of full camera recordings
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="v2thegreat/bambu-timelapse-dataset",
        repo_type="dataset",
        allow_patterns=["train/timelapses/**", "README.md"],
        local_dir=str(RAW_TRAIN),
        max_workers=8,
    )
    print("train download done")


def download_test():
    df = pd.read_csv(LABELS / "test_videos.csv")
    # some rows share a video (e.g. two prints in one video), only download once
    for vid, url in df.drop_duplicates("video_id")[["video_id", "url"]].values:
        out = RAW_TEST / f"{vid}.mp4"
        if out.exists():
            continue
        # 720p max, no audio needed
        cmd = [sys.executable, "-m", "yt_dlp", "-f",
               "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/b",
               "--remux-video", "mp4", "-o", str(RAW_TEST / f"{vid}.%(ext)s"), url]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(vid, "ok" if r.returncode == 0 else "FAILED\n" + r.stderr[-500:])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("test", "all"):
        download_test()
    if what in ("train", "all"):
        download_train()
