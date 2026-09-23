# RegionAligner: Bridging Ego-Exo Views for Object Correspondence via Unified Text-Visual Learning

**Yuhao Su, Ehsan Elhamifar** — Northeastern University

WACV 2026 · [Paper (CVF Open Access)](https://openaccess.thecvf.com/content/WACV2026/papers/Su_RegionAligner_Bridging_Ego-Exo_Views_for_Object_Correspondence_via_Unified_Text-Visual_WACV_2026_paper.pdf)

> **Status (Sept 2026): initial code release.** The supervised training / evaluation code and the preprocessing scripts are included. Pretrained checkpoints, cached features, and the unsupervised variant are coming soon. The code was extracted from research scripts and is still being re-verified end to end — if something does not run, please open an issue.

---

## Overview

Given a pair of synchronized egocentric / exocentric frames and a query mask marking one object in one view, the task is to segment the *same* object in the other view. Two things make this hard: real kitchens and workbenches are full of task-irrelevant clutter, and the same object looks radically different across the two viewpoints. RegionAligner attacks both with language. A small VLM (LLaVA-OneVision-0.5B) is asked for a short list of object phrases describing the current activity; an open-vocabulary detector (GroundingDINO) grounds those phrases to boxes, and their max-coverage union becomes a single *task-relevant region* that tells the model where to look. The phrases' CLIP embeddings are averaged into one semantic signature and fused into the visual features by cross-attention, so the model also knows *what* to look for. On top of the usual mask loss, training adds three levels of supervision: a region-level loss that pushes predictions inside the task region, an object-level loss on mask centroid and area, and a cross-view InfoNCE consistency loss over the co-visible objects in a frame pair — the last directly targeting the ego-exo appearance gap. The correspondence backbone is a COCO-pretrained DCAMA with a Swin-B encoder.

---

## Repository structure

```
.
├── train_regionaligner.py            # supervised training entry (DDP)
├── eval_regionaligner.py             # evaluation entry: IoU / Loc. / Contour Acc.
├── regionaligner_train_dataset.py    # image-level cross-view dataset (training)
├── regionaligner_eval_dataset.py     # region + text cross-view dataset (eval / validation)
├── contour_acc.py                    # IoU, boundary F-measure, centroid distance metrics
├── configs/
│   └── paths.py                      # ALL dataset / cache locations live here
├── common/
│   ├── config.py                     # argparse definition
│   └── utils.py                      # seeding helpers
├── model/
│   ├── DCAMA_backbone_outside.py     # correspondence model + the three-level losses
│   ├── TextVisualAligner.py          # MultiScaleTextFuser: cross-attention text-visual fusion
│   └── base/
│       ├── swin_transformer.py       # Swin-B feature extractor
│       └── transformer.py            # attention / positional-encoding blocks
└── preprocess/
    ├── llava_extract_object_phrases.py  # Stage 1a: VLM object phrases
    ├── llava_postprocess_phrases.py     # Stage 1b: clean noun phrases
    ├── gdino_detect_boxes.py            # Stage 1c: ground phrases to boxes
    └── make_max_coverage_region.py      # Stage 1d: max-coverage task region B_R
```

`model/DCAMA_backbone_outside.py` holds the loss functions that implement the paper's contributions: `region_loss` / `region_object_loss` (region + centroid + area) and `cycle_consistency_contrastive_loss_with_dice` (the cross-view InfoNCE term).

---

## Environment

The reported results were produced with Python 3.7, PyTorch 1.13.1 and CUDA 11.7.

```bash
conda create -n regionaligner python=3.7
conda activate regionaligner
pip install -r requirements.txt
```

Versions not recorded in the original environment are left unpinned in `requirements.txt`.

The `preprocess/` scripts need a *separate* environment: the VLM and the detector require a much newer `transformers` (and torch) than the segmentation model. See the commented block at the bottom of `requirements.txt`.

---

## Data preparation

All paths are configured in one place: **`configs/paths.py`** (each entry also reads an environment variable, so you can override without editing the file). Fill it in before running anything.

1. **Ego-Exo4D v2.** Download the release and the object-correspondence annotations from <https://ego-exo4d-data.org/>. Access requires accepting the Ego-Exo4D license — this repository ships no frames, masks or annotations. Set `EGOEXO_RELEASE_ROOT`.

2. **Resize frames and export masks.** Resize every frame so the short side is 480 px into `FRAME_PATH` (`<take>/<cam>/<frame>.jpg`), and export the per-object correspondence masks as `<frame>_gnd.pt` under `LABEL_PATH`. Ego (Aria) frames are square, exo (GoPro) frames are 16:9; the code relies on the substring `aria` in the path to tell them apart.

3. **Build the frame-pair index.** Produce `total_info.pt` and `mask_only_info.pt` in `DATA_INFO_ROOT`: the lists of synchronized ego/exo frame pairs (restricted to frames where the object is visible in both views) and their per-object mask paths, following the official train / validation split. All results in the paper are reported on the official **validation** set, since test annotations are held out for the challenge.

4. **VLM object phrases** (Stage 1a–1b):
   ```bash
   python preprocess/llava_extract_object_phrases.py \
       --model_path /path/to/llava-onevision-qwen2-0.5b-ov/ \
       --frame_list  /path/to/frames_to_caption.pt \
       --out         /path/to/llava_phrases/train_phrases_raw.pt

   python preprocess/llava_postprocess_phrases.py \
       --inputs /path/to/llava_phrases/train_phrases_raw.pt \
       --out    /path/to/llava_phrases/train_phrases.pt
   ```
   Run once for the training frames and once for the validation frames, then point `LLAVA_TEXT_TRAIN` and `LLAVA_TEXT_TEST` at the two outputs.

5. **Task-relevant region** (Stage 1c–1d):
   ```bash
   python preprocess/gdino_detect_boxes.py \
       --phrases /path/to/llava_phrases/train_phrases.pt \
       --out     /path/to/regions/train_boxes.pt

   python preprocess/make_max_coverage_region.py \
       --boxes /path/to/regions/train_boxes.pt \
       --out   /path/to/regions/max_region.pt
   ```
   Set `MAX_REGION_PATH` to the result.

6. **CLIP text-feature cache.** The dataloaders read one `<object_id>.npy` CLIP text embedding per object name from `TEXT_FEAT_PATH`, indexed by the `reverse_name_map_total.pt` name→id lookup (`NAME_MAP_PATH`). The script that produced this cache is **not yet included** — see below.

7. **Backbones.** Download the Swin-B ImageNet-22k→1k checkpoint used by DCAMA and place it at `--feature_extractor_path`, and the COCO-20i pretrained DCAMA weights for `--load`:
   - Swin-B: <https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window12_384_22kto1k.pth>
   - COCO-pretrained DCAMA: see <https://github.com/pawn-sxy/DCAMA>

> ### Pretrained checkpoints and cached features: coming soon
>
> The following are not yet in this repository and will be released separately:
> - the RegionAligner checkpoints reproducing the paper numbers (the model is saved as **two** files per epoch: a `*_visual_*.pt` segmentation checkpoint and a `*_fuser_*.pt` text-fusion checkpoint — both are needed);
> - the precomputed CLIP text-feature cache and its `reverse_name_map_total.pt`, together with the script that builds them;
> - the frame-pair index files (`total_info.pt`, `mask_only_info.pt`) and the script that builds them from the official splits;
> - the **unsupervised** variant (FastSAM proposals + bidirectional-Dice reciprocal consistency, top-15% pseudo-labels), which depends on additional dataloaders not included in this minimal release.

---

## Training

Distributed training, one process per GPU. Training starts from the COCO-pretrained DCAMA weights; the object-level losses are switched on after epoch 15, and the learning rate decays by 0.2 at epochs 10 and 20.

```bash
python -u -m torch.distributed.launch \
    --nnodes=1 --nproc_per_node=4 --node_rank=0 --master_port=16000 \
    train_regionaligner.py \
    --backbone swin \
    --feature_extractor_path ./backbones/swin_base_patch4_window12_384_22kto1k.pth \
    --load ./coco-20i/swin_fold0.pt \
    --nepoch 30 \
    --bsz 7 \
    --nworker 14 \
    --lr 5e-4 \
    --train_step 1 \
    --max_num_objects 5 \
    --save_dir ./checkpoints \
    --exp_name regionaligner
```

Useful flags (full list in `common/config.py`):

| flag | meaning |
| --- | --- |
| `--load` | COCO-pretrained DCAMA checkpoint to initialise from |
| `--text_fuser_path` | resume the text fuser from a checkpoint (omit to train it from scratch) |
| `--train_step` | stride over training pairs; `1` = full set, `10` = the 10% subset used for all ablations |
| `--val_step`, `--test_step` | stride over the monitoring subsets |
| `--max_num_objects` | co-visible objects grouped into one sample (5 in the paper) |
| `--save_dir`, `--exp_name` | where per-epoch `*_visual_*.pt` / `*_fuser_*.pt` checkpoints are written |

Inputs are resized and padded to 480×480 and interpolated to 384×384 to match DCAMA. No data augmentation is used.

## Evaluation

```bash
python eval_regionaligner.py \
    --backbone swin \
    --feature_extractor_path ./backbones/swin_base_patch4_window12_384_22kto1k.pth \
    --load ./checkpoints/regionaligner_visual_20.pt \
    --text_fuser_path ./checkpoints/regionaligner_fuser_20.pt \
    --bsz 1 --nworker 8
```

This reports, for both directions, IoU, Contour Accuracy and the Location Score (normalized centroid distance, lower is better). Reference numbers from the paper (Ego-Exo4D v2 validation set):

| setting | ego query IoU | exo query IoU |
| --- | --- | --- |
| RegionAligner (supervised) | 29.15 | 33.18 |
| RegionAligner (unsupervised) | 15.74 | 20.54 |

---

## Citation

```bibtex
@inproceedings{su2026regionaligner,
  title     = {RegionAligner: Bridging Ego-Exo Views for Object Correspondence via Unified Text-Visual Learning},
  author    = {Su, Yuhao and Elhamifar, Ehsan},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  pages     = {3265--3272},
  year      = {2026}
}
```

---

## Acknowledgements

This work builds on several open-source projects:

- **DCAMA** — <https://github.com/pawn-sxy/DCAMA> (Shi et al., ECCV 2022). The correspondence backbone and the `model/` + `common/` scaffolding are derived from it.
- **Swin Transformer** — <https://github.com/microsoft/Swin-Transformer> (MIT). `model/base/swin_transformer.py`.
- **LLaVA-NeXT / LLaVA-OneVision** — <https://github.com/LLaVA-VL/LLaVA-NeXT>. Object-phrase extraction.
- **GroundingDINO** — <https://github.com/IDEA-Research/GroundingDINO>, used via its HuggingFace port `IDEA-Research/grounding-dino-base`. Phrase grounding.
- **FastSAM** — <https://github.com/CASIA-IVA-Lab/FastSAM>. Mask proposals for the unsupervised variant.
- **CLIP** — <https://github.com/openai/CLIP>. Text embeddings for the semantic signature.
- **Ego-Exo4D** — <https://ego-exo4d-data.org/>. The dataset, used under its own license.

See `LICENSE` for the third-party notices.

This work was supported by ARPA-H (1AY2AX000062), NSF (IIS-2115110), ONR (N000142512287) and DARPA (HR00112220001).
