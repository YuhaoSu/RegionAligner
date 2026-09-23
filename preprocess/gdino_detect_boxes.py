r"""
Stage 1c -- Ground the object phrases with an open-vocabulary detector.

Feeds each frame together with its cleaned object phrases into GroundingDINO
and stores every returned box, label and score. `make_max_coverage_region.py`
then collapses these per-frame detections into the single max-coverage
task-relevant region B_R used by the model.

Uses the HuggingFace port of GroundingDINO
(`IDEA-Research/grounding-dino-base`), so only `transformers` is required.

Example
-------
python preprocess/gdino_detect_boxes.py \
    --phrases /path/to/llava_phrases/train_phrases.pt \
    --out /path/to/regions/train_boxes.pt \
    --model_id IDEA-Research/grounding-dino-base
"""
import argparse
import os
import time

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phrases', type=str, required=True,
                        help='.pt dict {frame_path: "phrase. phrase. "} from llava_postprocess_phrases.py')
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--model_id', type=str, default='IDEA-Research/grounding-dino-base',
                        help='HF model id, or a local directory holding the weights')
    parser.add_argument('--box_threshold', type=float, default=0.15)
    parser.add_argument('--text_threshold', type=float, default=0.15)
    parser.add_argument('--save_every', type=int, default=5000)
    args = parser.parse_args()

    phrases = torch.load(args.phrases)
    frame_list = list(phrases.keys())
    print("frames to detect:", len(frame_list))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id).to(device)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    region_output = {}
    error_list = []
    time_s = time.time()

    for idx, frame_path in enumerate(frame_list):
        try:
            total_text = phrases[frame_path]

            image = Image.open(frame_path)
            inputs = processor(images=image, text=total_text, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold,
                target_sizes=[image.size[::-1]]
            )
            region_output[frame_path] = results[0]
            if (idx + 1) % args.save_every == 0:
                print(total_text)
                print(results[0]['labels'], results[0]['scores'])
        except Exception:
            print('error', frame_path)
            error_list.append(frame_path)

        if (idx + 1) % args.save_every == 0:
            print('finished', idx + 1, "frames, time used=", round(time.time() - time_s, 3))
            torch.save(region_output, args.out + ".partial")

    torch.save(region_output, args.out)
    torch.save(error_list, args.out + ".errors")
    print("wrote", args.out)


if __name__ == '__main__':
    main()
