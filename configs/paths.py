r"""
Central path configuration for RegionAligner.

Every path below was an absolute path hard-coded on the authors' lab machine.
Set them here (or via the matching environment variables) before running
training / evaluation.

None of the referenced artifacts are shipped with this repository:
  * Ego-Exo4D v2 frames and correspondence masks must be downloaded from
    https://ego-exo4d-data.org/ and preprocessed (see README, "Data preparation").
  * The LLaVA-OneVision object-phrase caches, the GroundingDINO region cache and
    the CLIP text-feature cache are produced by the scripts in `preprocess/`.
  * Pretrained checkpoints: coming soon.
"""
import os

# --------------------------------------------------------------------------- #
# 1. Ego-Exo4D v2 release + preprocessed correspondence data
# --------------------------------------------------------------------------- #
# Root of the official Ego-Exo4D v2 download.
EGOEXO_RELEASE_ROOT = os.environ.get(
    "EGOEXO_RELEASE_ROOT", "/path/to/Ego-Exo4D/")

# Root of the preprocessed correspondence data derived from the release.
PROCESSED_ROOT = os.environ.get(
    "EGOEXO_PROCESSED_ROOT", "/path/to/Ego-Exo4D/processed_correspondence/")

# RGB frames resized so that the short side is 480 px.
#   layout: <FRAME_PATH>/<take_name>/<cam_name>/<frame_number>.jpg
FRAME_PATH = os.environ.get("EGOEXO_FRAME_PATH", PROCESSED_ROOT + "480_frames/")

# Per-object ground-truth correspondence masks.
#   layout: <LABEL_PATH>/<take_name>/<...>/<cam_name>/<frame_number>_gnd.pt
LABEL_PATH = os.environ.get("EGOEXO_LABEL_PATH", PROCESSED_ROOT + "gnd_masks/")

# Cached CLIP text embeddings, one `<object_id>.npy` per object name.
TEXT_FEAT_PATH = os.environ.get(
    "EGOEXO_TEXT_FEAT_PATH", PROCESSED_ROOT + "processed_obj_text_features/")

# Alternative CLIP variant (ViT-L/14) text-feature cache, same layout.
VL14_TEXT_FEAT_PATH = os.environ.get(
    "EGOEXO_VL14_TEXT_FEAT_PATH", PROCESSED_ROOT + "VL14_processed_obj_text_features/")

# object-name -> object-id lookup that indexes the .npy caches above.
NAME_MAP_PATH = os.environ.get(
    "EGOEXO_NAME_MAP_PATH", TEXT_FEAT_PATH + "reverse_name_map_total.pt")
VL14_NAME_MAP_PATH = os.environ.get(
    "EGOEXO_VL14_NAME_MAP_PATH", VL14_TEXT_FEAT_PATH + "reverse_name_map_total.pt")

# --------------------------------------------------------------------------- #
# 2. Frame-pair index built from the official Ego-Exo4D splits
# --------------------------------------------------------------------------- #
# Directory holding `total_info.pt` and `mask_only_info.pt`: the lists of
# synchronised ego/exo frame pairs and their per-object mask paths.
DATA_INFO_ROOT = os.environ.get("EGOEXO_DATA_INFO_ROOT", "/path/to/data_info")

# --------------------------------------------------------------------------- #
# 3. Caches produced by preprocess/ (Stage 1 of the method)
# --------------------------------------------------------------------------- #
# LLaVA-OneVision object phrases, after spaCy noun-phrase post-processing.
LLAVA_TEXT_TRAIN = os.environ.get(
    "REGIONALIGNER_LLAVA_TEXT_TRAIN", "/path/to/llava_phrases/train_phrases.pt")
LLAVA_TEXT_TEST = os.environ.get(
    "REGIONALIGNER_LLAVA_TEXT_TEST", "/path/to/llava_phrases/test_phrases.pt")
# Ablation-only caches (full-sentence prompt / GPT-4o-mini VLM).
LLAVA_TEXT_FULL = os.environ.get(
    "REGIONALIGNER_LLAVA_TEXT_FULL", "/path/to/llava_phrases/full_sentence_phrases.pt")
GPT_TEXT = os.environ.get(
    "REGIONALIGNER_GPT_TEXT", "/path/to/gpt_phrases/gpt_phrases.pt")

# GroundingDINO max-coverage task-relevant region, one box per frame.
MAX_REGION_PATH = os.environ.get(
    "REGIONALIGNER_MAX_REGION_PATH", "/path/to/regions/max_region.pt")

# Ablation-only: per-frame NMS box regions.
NMS_BOXES_PATH = os.environ.get(
    "REGIONALIGNER_NMS_BOXES_PATH", "/path/to/regions/no_overlap_nms_box_regions/")

# --------------------------------------------------------------------------- #
# 4. Misc
# --------------------------------------------------------------------------- #
# Scratch directory for the optional mask-blending debug visualisations.
VIS_OUT_DIR = os.environ.get("REGIONALIGNER_VIS_OUT_DIR", "./vis_debug/")

# Legacy prefix: the cached *_info.pt indices were written on the authors'
# machine with this prefix, and the dataloaders rewrite it to PROCESSED_ROOT at
# load time. If you rebuild the indices yourself, set both to the same value so
# the rewrite becomes a no-op.
LEGACY_PATH_PREFIX = os.environ.get("EGOEXO_LEGACY_PATH_PREFIX", PROCESSED_ROOT)
