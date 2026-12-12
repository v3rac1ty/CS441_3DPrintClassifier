# Model card: 3D print failure detector

Format loosely follows Mitchell et al., "Model Cards for Model Reporting" (FAT* 2019), from lecture 22.
The data side is in [DATA_CARD.md](DATA_CARD.md).

## Model
- **Recommended model:** the ensemble (`m_ensemble`). It averages two scores: the CLIP probe trained on Masamsa + Bambu frames, and the CLIP zero-shot score.
  The score is then smoothed with a causal 15-frame moving average.
  The pause rule raises an alarm when p(failure) > 0.5 (picked on my Bambu prints).
- **Runner-up:** the ResNet-18 fine-tuned on Masamsa (`m_ft_resnet`). It had zero false alarms on the normal test prints but detected fewer failures.
- **Input:** one RGB frame per layer from a fixed camera (a layer-change timelapse).
- **Output:** p(failure) for each frame, plus a pause/no-pause decision. The ensemble does not say which kind of failure it is.
- Code: `src/train_masamsa.py`. Everything is described in the report and in `notebook.ipynb`.

## Intended use
- Hobbyists or small print farms who want a print paused when it is clearly failing and nobody is watching.
- It is a safety net, not a guarantee. It is meant to stop a failed print early, not to make it safe to leave a printer completely unattended.
- **Out of scope:**
  - Fire, smoke or electrical safety. It only sees what the camera sees.
  - Small quality defects such as stringing, warping corners or under-extrusion.
  - Close-up nozzle cameras.
  - Anything that needs the failure type, since the ensemble only outputs failure vs normal.

## Evaluation data
- 37 prints cut from 27 public YouTube timelapses, collected and labeled by me: 23 failed (14 spaghetti, 8 bed detachment, 1 nozzle blob) and 14 normal.
- The printers include Enders, Prusas, Vorons, an Anet A8, an Ultimaker 2, a delta and a few Bambus, filmed from many camera angles.
- None of it was used for training or for picking settings.

## Results (test set)
| Metric | Ensemble | ResNet-18 on Masamsa |
|---|---|---|
| Frame AP [95% CI] (chance 0.27) | 0.81 [0.67, 0.91] | 0.80 [0.65, 0.90] |
| Failed prints detected | 14 / 23 | 11 / 23 |
| Normal prints with a false alarm | 2 / 14 | 0 / 14 |
| Median detection delay (fraction of print) | 7% | 14% |

**Results by failure type** (`results/test_by_failure_type.csv`, `results/fig_by_failure_type.png`). The ensemble handles spaghetti and bed detachment about equally well:
- Spaghetti: 9 of 14 prints detected, frame AP 0.71 (chance 0.17).
- Bed detachment: 5 of 8 prints detected, frame AP 0.77 (chance 0.13).
- Nozzle blob: the one test print was missed.

With only 8 bed detachment prints and 1 nozzle blob, nothing can be concluded about the rarer types.

## Limitations
- **Small test set.** The confidence intervals are wide, and the top four models can't be separated statistically.
- **The threshold doesn't transfer perfectly.** The pause threshold was picked on Bambu prints. At a different threshold, the same model can detect about 74% of failed test prints with 1 false alarm out of 14 (`results/fig_print_tradeoff.png`). A user should calibrate the threshold on a few prints from their own printer.
- **Domain gap.**
  - The training cameras look different from the test cameras. A linear classifier on CLIP features tells Bambu frames from the YouTube test frames with 96% balanced accuracy. For Masamsa vs YouTube it is 75%, so Masamsa is closer to the test domain but not the same (`results/extras/domain_separability.csv`, `results/fig_tsne_clip.png`).
  - A printer or camera setup unlike any in training (for example a top-down camera, very dark lighting, or heavy video overlays) may work worse.
- **Late detection.** Failures are detected a median of 16 frames (about 7% of the print) after the labeled start. A failure that does damage within a few layers, such as a nozzle blob, may be caught too late.
- **Labels.**
  - All labels are mine. The failure start is a judgment call, defined in advance as the first frame where a person can see the failure.
  - An AI assistant made a first pass to flag candidate failures in the training prints. I reviewed every flagged print myself.

## Risks and ethical considerations (lecture 21 and 22)
- **Automation bias.** People tend to trust an automated system over their own judgment. If users assume "the camera will catch it" and stop checking prints, a missed failure (9 of 23 in testing) can waste more filament than before. Worse, it could leave a hot printer running on a mess of plastic. The tool should be presented as a backup, with the miss rate stated.
- **False pauses** cost time and can ruin a print that was fine (a long pause can cause a visible seam). That is why I evaluate with a false-alarm budget.
- **Data and privacy.** The test videos belong to their uploaders. I only use frames for evaluation and don't re-host them: the repo has the video IDs, my segment times and the labels. The training datasets are public Hugging Face datasets. The Masamsa dataset lists no license, so I use it only for training and don't redistribute it.
- **CNNs fine-tuned on Masamsa can overfit its few videos, and bigger is not better.** A YOLO26n classifier trained on the same images scored 0.99 AP on Masamsa but only 0.40 on the YouTube prints and detected none of them. Across sizes, every YOLO26 (n to x) and ResNet (18 to 152) scored 0.99-1.00 on Masamsa validation, but 0.36-0.63 (YOLO26) and 0.68-0.81 (ResNet) on the YouTube prints, with no trend in size; ResNet-18 was the best ResNet (`results/extras/*_sizes.csv`, `results/fig_model_size.png`). In-domain validation can't pick the model that transfers.
- **Training failures are narrow.** Masamsa's training failures are mostly spaghetti (243 of 299 images) plus some first-layer failures, from about 9 source videos. It has no bed detachments, layer shifts or nozzle blobs (`labels/masamsa_failure_types.csv`), so failures that never turn into spaghetti or loose strands may be missed.
- **Who could be left out.** The training data is mostly Bambu printers with the built-in camera, plus whatever printers are in Masamsa. Users with unusual or older setups are the ones most likely to get worse results. That is also why the test set uses many different printers.
