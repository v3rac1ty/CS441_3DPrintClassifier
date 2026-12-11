# Data card: 3D print failure detection

## Training data (public, used only for training/validation)
- **Source:** [v2thegreat/bambu-timelapse-dataset](https://huggingface.co/datasets/v2thegreat/bambu-timelapse-dataset) on Hugging Face (CC-BY-4.0). User-contributed layer-change timelapses from Bambu Lab printers, no labels.
- **What I used:** 405 timelapses from 3 contributors were downloaded. 387 could be decoded, and 355 were kept after labeling. Up to 300 evenly spaced frames were taken per print (58,323 frames total).
- **Labels (mine):** `labels/train_labels.csv` has `print_id, include, cls, failure_start`. Classes: 0 normal, 1 spaghetti, 2 layer shift, 3 bed detachment, 4 nozzle blob. Only 7 kept prints fail (6 spaghetti, 1 bed detachment), giving 489 failure frames (0.8%). Prints where I could not tell whether a failure happened were excluded (`include=0`), not guessed.

## Extra training data (public, round 2)
- **Source:** [Masamsa/3d-print-failure-detection](https://huggingface.co/datasets/Masamsa/3d-print-failure-detection) on Hugging Face. 2,714 images labeled normal (1,864) or failure (850). The dataset card lists no license, so it is used for training only and not redistributed.
- **Re-split (`src/build_binary_dataset.py`):** I did not use its published split, because 82 near-duplicate scenes cross it. Instead the script:
  1. Pools all rows.
  2. Groups near-duplicates into 981 scenes using a 64-bit dhash (Hamming distance of 6 or less).
  3. Drops the 27 scenes that have mixed labels.
  4. Drops the 75 scenes that hash-match any of my test frames. 55 images are exact matches, so the dataset includes some of the same YouTube videos.
  5. Splits by scene, per label, 70/15/15.
- **Second leak filter (`src/train_masamsa.py`):** drops 99 more scenes with CLIP cosine similarity of 0.93 or more to any test frame. Bambu frames never exceed 0.948.
- **Final counts:** 974 train images (299 failure), 215 validation images and 219 test images, with no scene shared between splits.
- **Failure types (my labels, `labels/masamsa_failure_types.csv`, summary from `src/masamsa_types.py`):**
  - Masamsa only says normal or failure. Its sources (Javiai/failures-3D-print: spaghetti or a generic "error" box; a Roboflow set with spaghetti, stringing and zits classes) don't use my failure types, so I sorted all 257 failure scenes by type and source video from contact sheets.
  - Of the 299 training failure images: 243 are spaghetti, 43 are first-layer failures (strands dragged across the bed), 9 are stringing, and 4 are other or unclear. There are no bed detachments, layer shifts or nozzle blobs.
  - They come from about 9 source videos, and 43% of them come from one Prusa timelapse. That video also appears in Masamsa's validation and test scenes, so Masamsa's own validation and test AP (~0.99) are optimistic.

## Test data (collected and labeled by me, used once for final evaluation)
- **Source:** 27 public YouTube timelapse videos from many different printers and camera setups (Ender, Prusa, Anet A8, delta printers, Bambu X1 and others). This is not a benchmark or ML-curated dataset. The video IDs are in `labels/test_segments.csv`, and `src/download_data.py` re-downloads them. The raw videos are not redistributed because the uploaders own them.
- **Curation:**
  - Compilation videos were split into separate prints at scene cuts. Non-timelapse clips (vlogs, handheld footage) and clips where the failure is not visible were excluded.
  - The result is 37 test prints: 23 failed (14 spaghetti, 8 bed detachment, 1 nozzle blob) and 14 normal. That is 8,415 frames, 2,278 of them failure frames.
- **Labeling protocol (fixed before running any model):** `failure_start` is the first frame where a person looking at that frame and the ones before it can see that the print has failed. Frames before it are normal and frames from it onward carry the failure class. Labels are in `labels/test_labels.csv` with frame indices into `frames/test_prints/<print_id>`.

## Splits
- Train/validation: 5-fold GroupKFold over training prints for the sklearn models, and an 80/20 GroupShuffleSplit by print for fine-tuning. Frames from one print never appear on both sides of a split.
- Test: the 37 YouTube prints. They were never used for picking hyperparameters, thresholds or alarm rules.

## Known issues
- Domain gap: all training prints are Bambu Lab printers with similar cameras, while the test prints come from many printers, angles and lighting setups.
- The training set has very few failures, and some normal labels may be wrong (a failure that only shows from a different angle).
- Failure-start frames are approximate to a few frames.
