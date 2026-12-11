# cuts each labeled test print out of its youtube video's frames into its own folder
# (some videos hold several prints, and most have intro/outro shots that aren't the print)
# input:  labels/test_segments.csv  (print_id, video_id, seg_start, seg_end, include, cls, failure_start_video, notes)
#         all frame numbers here are indices into data/frames/test/<video_id>/
# output: data/frames/test_prints/<print_id>/ and labels/test_labels.csv with failure_start re-indexed per print
import shutil
import numpy as np
import pandas as pd
from config import FRAMES, LABELS, MAX_FRAMES_PER_PRINT


def main():
    seg = pd.read_csv(LABELS / "test_segments.csv")
    out_rows = []
    for r in seg.itertuples():
        src = FRAMES / "test" / r.video_id
        dst = FRAMES / "test_prints" / r.print_id
        idxs = np.arange(int(r.seg_start), int(r.seg_end) + 1)
        # same density cap as training prints
        if len(idxs) > MAX_FRAMES_PER_PRINT:
            idxs = np.unique(np.linspace(idxs[0], idxs[-1], MAX_FRAMES_PER_PRINT).round().astype(int))
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        rows = []
        for j, i in enumerate(idxs):
            shutil.copy(src / f"{i:04d}.jpg", dst / f"{j:04d}.jpg")
            rows.append({"idx": j, "video_idx": i, "file": f"{j:04d}.jpg"})
        pd.DataFrame(rows).to_csv(dst / "frames.csv", index=False)
        # failure start in print-local index = first kept frame at/after the labeled video frame
        fs = -1
        if r.cls > 0 and r.failure_start_video == r.failure_start_video:
            fs = int(np.searchsorted(idxs, int(r.failure_start_video)))
        out_rows.append({"print_id": r.print_id, "video_id": r.video_id, "include": r.include, "cls": r.cls,
                         "failure_start": fs, "n_kept": len(idxs), "notes": r.notes})
    pd.DataFrame(out_rows).to_csv(LABELS / "test_labels.csv", index=False)
    print(len(out_rows), "test prints written")


if __name__ == "__main__":
    main()
