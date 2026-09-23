r"""
Stage 1d -- Collapse GroundingDINO detections into one task-relevant region.

For every frame:
  1. NMS the detections (IoU 0.75) to drop near-duplicate boxes;
  2. discard boxes covering more than 60% of the frame (these are usually the
     detector latching onto the whole scene) and boxes whose label is a
     scene-level stop-word;
  3. take the *max-coverage* box -- the tight union of everything that
     survived -- as the task-relevant region B_R;
  4. if that union still covers less than 20% of the frame, the detections are
     judged unreliable and B_R falls back to the full frame.

Writes `{frame_path: tensor(1, 4)}` in xyxy, which is `MAX_REGION_PATH` in
configs/paths.py.

Example
-------
python preprocess/make_max_coverage_region.py \
    --boxes /path/to/regions/train_boxes.pt \
    --out /path/to/regions/max_region.pt
"""
import argparse
import os
import time

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.utils import draw_bounding_boxes

# Scene-level labels that must never define the task region.
REMOVE_LABELS = ['person', 'wall', 'floor', 'camera', 'background', 'door', 'other item']

# Frame geometry after the 480px resize: Aria (ego) frames are square,
# the GoPro (exo) frames are 16:9.
EGO_IMAGE_SIZE = 480 * 480
EXO_IMAGE_SIZE = 480 * 270


def LoadImg(path):
    return Image.open(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boxes', type=str, nargs='+', required=True,
                        help='one or more .pt shards from gdino_detect_boxes.py')
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--nms_iou', type=float, default=0.75)
    parser.add_argument('--max_box_ratio', type=float, default=0.6,
                        help='drop any single box larger than this fraction of the frame')
    parser.add_argument('--min_region_ratio', type=float, default=0.2,
                        help='below this fraction the region falls back to the full frame')
    parser.add_argument('--vis_dir', type=str, default=None,
                        help='optional directory for sanity-check box/region overlays')
    parser.add_argument('--vis_every', type=int, default=1000)
    args = parser.parse_args()

    detections = {}
    for p in args.boxes:
        detections.update(torch.load(p))
    frame_list = list(detections.keys())
    print('total', len(frame_list), 'frames')

    if args.vis_dir:
        os.makedirs(args.vis_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    max_region = {}
    effective_region = 0
    time_s = time.time()

    for frame_ind, frame_path in enumerate(frame_list):
        # 'aria' identifies the egocentric (square) camera in Ego-Exo4D.
        image_size = EGO_IMAGE_SIZE if 'aria' in frame_path else EXO_IMAGE_SIZE

        gdino_output = detections[frame_path]
        boxes = gdino_output['boxes'].cpu()
        labels = gdino_output['labels']
        scores = gdino_output['scores'].cpu()

        cur_subset = torchvision.ops.nms(boxes, scores, iou_threshold=args.nms_iou)
        new_boxes = []
        new_labels = []
        for cur_ind in range(len(cur_subset)):
            cur_label = labels[cur_ind]
            cur_boxes = boxes[cur_ind]  # (4,) xyxy
            cur_box_size = (cur_boxes[2] - cur_boxes[0]) * (cur_boxes[3] - cur_boxes[1])

            # remove very large box
            if cur_box_size > args.max_box_ratio * image_size:
                continue
            if any([remove_word in cur_label for remove_word in REMOVE_LABELS]):
                continue
            if cur_label == 'it':
                continue
            new_boxes.append(cur_boxes.view(1, 4))
            new_labels.append(cur_label)

        if len(new_labels) > 0:
            new_boxes = torch.cat(new_boxes, dim=0)
            new_region = torch.zeros(1, 4)
            new_region[0, 0] = torch.min(new_boxes[:, 0])
            new_region[0, 1] = torch.min(new_boxes[:, 1])
            new_region[0, 2] = torch.max(new_boxes[:, 2])
            new_region[0, 3] = torch.max(new_boxes[:, 3])
            # a too-small union means the detections are unreliable -> use the full frame
            if (new_region[0, 2] - new_region[0, 0]) * (new_region[0, 3] - new_region[0, 1]) <= args.min_region_ratio * image_size:
                new_region[0, 0] = 0
                new_region[0, 1] = 0
                new_region[0, 2] = 480
                new_region[0, 3] = 480
            else:
                effective_region = effective_region + 1
            max_region[frame_path] = new_region

            if args.vis_dir and (frame_ind + 1) % args.vis_every == 0:
                frame = torch.from_numpy(np.asarray(LoadImg(frame_path))).permute(2, 0, 1).to(torch.float)
                box_img = draw_bounding_boxes(frame.to(torch.uint8), boxes=new_boxes, labels=new_labels)
                box_img = box_img.permute(1, 2, 0).cpu().detach().numpy().astype(np.uint8)
                Image.fromarray(box_img).save(os.path.join(args.vis_dir, str(frame_ind) + "_box.png"))

                frame = torch.from_numpy(np.asarray(LoadImg(frame_path))).permute(2, 0, 1).to(torch.float)
                box_img = draw_bounding_boxes(frame.to(torch.uint8), boxes=new_region)
                box_img = box_img.permute(1, 2, 0).cpu().detach().numpy().astype(np.uint8)
                Image.fromarray(box_img).save(os.path.join(args.vis_dir, str(frame_ind) + "_region.png"))

        if (frame_ind + 1) % 20000 == 0:
            print("finished", frame_ind + 1, "effective", effective_region,
                  "time used", round(time.time() - time_s, 3))

    torch.save(max_region, args.out)
    print("wrote", args.out, "-- effective regions:", effective_region, "/", len(frame_list))


if __name__ == '__main__':
    main()
