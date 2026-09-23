r"""
Stage 1a -- Task-relevant object phrases from a VLM.

Runs LLaVA-OneVision-0.5B over every Ego-Exo4D frame and asks it for a short
list of objects involved in (or near) the current activity. The paper
deliberately asks for *object phrases* rather than a full sentence description:
phrases are cheaper to produce and far less ambiguous to ground.

The raw generations are written to a single `.pt` dict {frame_path: [text]},
which `llava_postprocess_phrases.py` then reduces to clean noun phrases.

Requires a local checkout of LLaVA-NeXT (https://github.com/LLaVA-VL/LLaVA-NeXT)
on the PYTHONPATH, and the llava-onevision-qwen2-0.5b-ov weights.

Example
-------
python preprocess/llava_extract_object_phrases.py \
    --model_path /path/to/llava-onevision-qwen2-0.5b-ov/ \
    --frame_list /path/to/frames_to_caption.pt \
    --out /path/to/llava_phrases/train_phrases_raw.pt
"""
import argparse
import copy
import os
import time
import warnings

import torch
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

warnings.filterwarnings("ignore")

# The fixed prompt used for every frame in the paper.
PROMPT = (
    "please output a list of objects that are related to the activity in this "
    "image, and objects that are close to the objects related to the activity. "
    "Please only output a list of objects."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_path', type=str, required=True,
                        help='local path to llava-onevision-qwen2-0.5b-ov')
    parser.add_argument('--model_name', type=str, default='llava_qwen')
    parser.add_argument('--frame_list', type=str, required=True,
                        help='.pt file holding a list of absolute frame paths to caption')
    parser.add_argument('--out', type=str, required=True,
                        help='.pt file the {frame_path: [generation]} dict is written to')
    parser.add_argument('--conv_template', type=str, default='qwen_1_5')
    parser.add_argument('--max_new_tokens', type=int, default=4096)
    parser.add_argument('--start', type=int, default=0,
                        help='shard start index, for splitting the job across GPUs')
    parser.add_argument('--end', type=int, default=-1,
                        help='shard end index (-1 = to the end of the list)')
    parser.add_argument('--save_every', type=int, default=5000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # attn_implementation=None avoids the flash-attention dependency.
    tokenizer, model, image_processor, max_length = load_pretrained_model(
        args.model_path, None, args.model_name, device_map="auto",
        attn_implementation=None)
    model.eval()

    all_frames = torch.load(args.frame_list)
    all_frames = all_frames[args.start:] if args.end < 0 else all_frames[args.start:args.end]
    print("frames to caption:", len(all_frames))

    question = DEFAULT_IMAGE_TOKEN + PROMPT
    frame_output = {}
    error_list = []
    time_s = time.time()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for frame_path_ind in range(len(all_frames)):
        frame_path = all_frames[frame_path_ind]
        try:
            im = Image.open(frame_path).convert('RGB')
            image_tensor = process_images([im], image_processor, model.config)
            image_tensor = [_image.to(dtype=torch.float16, device=device) for _image in image_tensor]

            conv = copy.deepcopy(conv_templates[args.conv_template])
            conv.append_message(conv.roles[0], question)
            conv.append_message(conv.roles[1], None)
            prompt_question = conv.get_prompt()

            input_ids = tokenizer_image_token(
                prompt_question, tokenizer, IMAGE_TOKEN_INDEX,
                return_tensors="pt").unsqueeze(0).to(device)
            image_sizes = [im.size]

            cont = model.generate(
                input_ids,
                images=image_tensor,
                image_sizes=image_sizes,
                do_sample=False,
                temperature=0,
                max_new_tokens=args.max_new_tokens,
            )
            text_outputs = tokenizer.batch_decode(cont, skip_special_tokens=True)
            frame_output[frame_path] = text_outputs
            if (frame_path_ind + 1) % args.save_every == 0:
                print(frame_path)
                print(text_outputs)
        except Exception:
            print("error", frame_path)
            error_list.append(frame_path)

        if (frame_path_ind + 1) % args.save_every == 0:
            print('finished', frame_path_ind + 1, "time used:", time.time() - time_s)
            torch.save(frame_output, args.out + ".partial")

    torch.save(frame_output, args.out)
    torch.save(error_list, args.out + ".errors")
    print("wrote", args.out)


if __name__ == '__main__':
    main()
