# shared paths and settings for the whole project
# data is big so it lives outside OneDrive (Downloads), code + labels live in the repo
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(r"C:\Users\rishi\Downloads\CS441_FinalProject\data")

RAW_TRAIN = DATA / "raw_train"      # hugging face bambu timelapses
RAW_TEST = DATA / "raw_test"        # youtube videos I collected for testing
FRAMES = DATA / "frames"            # extracted frames, one folder per print
SHEETS = DATA / "contact_sheets"    # grids of frames used for labeling
FEATS = DATA / "features"           # cached feature arrays
CKPT = DATA / "checkpoints"

LABELS = REPO / "labels"
RESULTS = REPO / "results"

# frames are resized so the short side is this many pixels before saving
FRAME_SHORT_SIDE = 256
# cap on how many frames we keep per print (sampled evenly) so long prints dont dominate
MAX_FRAMES_PER_PRINT = 300

# class ids (same as the proposal)
CLASSES = ["normal", "spaghetti", "layer_shift", "bed_detachment", "nozzle_blob"]

for p in [RAW_TRAIN, RAW_TEST, FRAMES, SHEETS, FEATS, CKPT, LABELS, RESULTS]:
    p.mkdir(parents=True, exist_ok=True)
