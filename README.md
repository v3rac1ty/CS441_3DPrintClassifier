# 3D Print Failure Detector (CS 441 final project)

Rishi Vemulapalli (rishiv5)

Detects 3D print failures (spaghetti, layer shift, bed detachment, nozzle blob) from layer-change timelapse frames, then
pauses the print when p(failure) stays above a threshold for m frames in a row.
- Training data: the public Bambu Lab timelapse dataset (labeled by me) plus a leak-free re-split of the Masamsa failure dataset.
- Test data: 37 prints from 27 YouTube timelapses, collected and labeled by me.

See [DATA_CARD.md](DATA_CARD.md) for the data, [MODEL_CARD.md](MODEL_CARD.md) for intended use and limitations, and
[notebook.ipynb](notebook.ipynb) for a walkthrough with all results.

## Results (test set: 37 prints, 23 failed / 14 normal)
| Model | Train data | Test AP [95% CI] | Failed prints detected | Normal prints with false alarm |
|---|---|---|---|---|
| KNN on pixels (baseline) | Bambu | 0.24 [0.15, 0.37] | 1 / 23 | 4 / 14 |
| Random forest, hand features (baseline) | Bambu | 0.29 [0.17, 0.45] | 0 / 23 | 2 / 14 |
| CLIP zero-shot | none | 0.70 [0.49, 0.86] | 7 / 23 | 8 / 14 |
| Fine-tuned ResNet-18 | Bambu | 0.66 [0.45, 0.82] | 7 / 23 | 9 / 14 |
| CLIP probe | Masamsa | 0.79 [0.61, 0.91] | 13 / 23 | 4 / 14 |
| Fine-tuned ResNet-18 | Masamsa | 0.80 [0.65, 0.90] | 11 / 23 | 0 / 14 |
| CLIP kNN | Masamsa | 0.65 [0.47, 0.78] | 10 / 23 | 4 / 14 |
| YOLO26n classifier | Masamsa | 0.40 [0.28, 0.58] | 0 / 23 | 0 / 14 |
| Ensemble (CLIP probe + zero-shot) | Masamsa + Bambu | 0.81 [0.67, 0.91] | 14 / 23 | 2 / 14 |

The full table (17 models), significance tests and figures are in `results/`. Extra analyses (moving median vs mean
smoothing, learning curve, results by failure type, t-SNE of the domain gap, model-size comparison for ResNet and YOLO26) are in `results/extras/` and `results/fig_*`.

## Setup
```
py -3.10 -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # install the CUDA build of torch/torchvision from pytorch.org first
```
Data goes to `C:\Users\rishi\Downloads\CS441_FinalProject\data` by default (see `src/config.py`).

## Pipeline
```
python src/download_data.py                      # HF Bambu timelapses + YouTube test videos
python src/extract_frames.py train
python src/extract_frames.py test
python src/contact_sheets.py train               # 40-frame grids used for labeling
python src/make_test_prints.py                   # cut test videos into prints (labels/test_segments.csv)
python src/features.py train ; python src/features.py test_prints
python src/cnn_embed.py train ; python src/cnn_embed.py test_prints
python src/clip_embed.py train ; python src/clip_embed.py test_prints
python src/experiments.py                        # baselines, probes, novelty model, CLIP models
python src/finetune.py                           # fine-tuned ResNet-18 at 3 depths
python src/build_binary_dataset.py               # download + leak-free re-split of Masamsa (parquets in data/hf_binary_raw)
python src/train_masamsa.py                      # models trained on Masamsa
python src/train_yolo.py                         # YOLO26 classifier on Masamsa, sizes n/s/m/l/x (needs: pip install --no-deps ultralytics)
python src/resnet_sizes.py                       # ResNet-18/34/50/101/152 fine-tuned on Masamsa (size comparison)
python src/lecture_extras.py                     # CLIP kNN, smoothing ablation, learning curve, per-type results, t-SNE
python src/masamsa_types.py                      # summary of my failure-type labels for the Masamsa images
python src/analysis.py                           # bootstrap CIs, McNemar, figures
```

## Layout
- `src/`: all code
- `labels/`: my labels (`train_labels.csv`, `test_segments.csv`, `test_labels.csv`)
- `results/`: metrics tables, per-model predictions, figures
- `notebook.ipynb`: walkthrough of the data and results

## Credits
- Bambu timelapses: [v2thegreat/bambu-timelapse-dataset](https://huggingface.co/datasets/v2thegreat/bambu-timelapse-dataset) (CC-BY-4.0)
- [Masamsa/3d-print-failure-detection](https://huggingface.co/datasets/Masamsa/3d-print-failure-detection)
- The test videos belong to their YouTube uploaders (IDs listed in `labels/test_segments.csv`)
- ResNet-18 (He et al. 2016) and CLIP (Radford et al. 2021)
