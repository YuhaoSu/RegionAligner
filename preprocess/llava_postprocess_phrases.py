r"""
Stage 1b -- Reduce raw VLM generations to clean object phrases.

Takes the `{frame_path: [generation]}` dicts written by
`llava_extract_object_phrases.py`, strips the model's boilerplate preamble,
extracts noun chunks with spaCy and drops a small stop-list of scene-level
words (walls, ceilings, tripods, ...) that are never useful as a grounding
target. The result is `{frame_path: "phrase. phrase. phrase. "}`, which is
exactly the format both `gdino_detect_boxes.py` and the dataloaders consume.

Requires: pip install spacy && python -m spacy download en_core_web_sm

Example
-------
python preprocess/llava_postprocess_phrases.py \
    --inputs /path/to/raw_part1.pt /path/to/raw_part2.pt \
    --out /path/to/llava_phrases/train_phrases.pt
"""
import argparse

import torch
import spacy

# Scene-level words that are never a useful grounding target.
FILTER_WORDS = ["blind", "tripod", "window", "wall", "that", "object", "ceiling", "area"]

# Boilerplate the VLM prepends to its list.
PREAMBLES = [
    'Objects related to the activity include',
    'Objects related to the activity in this image include',
    'Objects close to these objects are',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=str, nargs='+', required=True,
                        help='one or more raw .pt shards from llava_extract_object_phrases.py')
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--spacy_model', type=str, default='en_core_web_sm')
    args = parser.parse_args()

    nlp = spacy.load(args.spacy_model)

    raw = {}
    for p in args.inputs:
        raw.update(torch.load(p))
    print("frames to post-process:", len(raw))

    processed = {}
    for key, value in raw.items():
        text_value = value[0] if isinstance(value, (list, tuple)) else value

        for preamble in PREAMBLES:
            text_value = text_value.replace(preamble, '')
        text_value = text_value.replace(',', '.')
        text_value = text_value.replace('\n', '.')
        text_value = text_value.replace('-', '')
        text_value = text_value.replace('. and', '.')

        doc = nlp(text_value)
        noun_phrases = [
            chunk.text for chunk in doc.noun_chunks
            if not any(w in chunk.text.lower() for w in FILTER_WORDS)
        ]
        noun_phrases = list(set(noun_phrases))  # drop duplicates

        processed[key] = "".join(phrase + '. ' for phrase in noun_phrases)

    torch.save(processed, args.out)
    print("wrote", args.out)


if __name__ == '__main__':
    main()
