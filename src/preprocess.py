import os
import re
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter

DATA_DIR = "data/atco2_1h"
OUTPUT_DIR = "data/processed"

TARGET_ENTITIES = {
    "callsign": "CALLSIGN",
    "command": "COMMAND",
    "value": "VALUE"
}

random.seed(42)


def parse_annotated_text(text):
    """
    Convert ATCO2 inline annotations into tokens and BIO labels.
    """

    # Match any [#tag]text[/#tag]
    pattern = re.compile(
        r"\[#([^\]]+)\](.*?)\[/#\1\]",
        re.IGNORECASE
    )

    tokens = []
    labels = []

    position = 0

    for match in pattern.finditer(text):

        # -------------------------
        # Text before the entity
        # -------------------------
        before = text[position:match.start()].strip()

        if before:
            before_tokens = before.split()

            tokens.extend(before_tokens)
            labels.extend(["O"] * len(before_tokens))

        tag = match.group(1).lower()
        entity_text = match.group(2).strip()

        entity_tokens = entity_text.split()

        # -------------------------
        # Target NER entity
        # -------------------------
        if tag in TARGET_ENTITIES and entity_tokens:

            entity_name = TARGET_ENTITIES[tag]

            tokens.extend(entity_tokens)

            labels.append(f"B-{entity_name}")

            if len(entity_tokens) > 1:
                labels.extend(
                    [f"I-{entity_name}"] *
                    (len(entity_tokens) - 1)
                )

        # -------------------------
        # Non-target annotation
        # Keep words, remove markup
        # -------------------------
        else:
            tokens.extend(entity_tokens)
            labels.extend(["O"] * len(entity_tokens))

        position = match.end()

    # -------------------------
    # Remaining text
    # -------------------------
    remaining = text[position:].strip()

    if remaining:
        remaining_tokens = remaining.split()

        tokens.extend(remaining_tokens)
        labels.extend(["O"] * len(remaining_tokens))

    return tokens, labels


def load_dataset():

    examples = []

    for filename in os.listdir(DATA_DIR):

        if not filename.endswith(".xml"):
            continue

        path = os.path.join(DATA_DIR, filename)

        try:
            tree = ET.parse(path)
        except ET.ParseError:
            print(f"Skipping invalid XML: {filename}")
            continue

        root = tree.getroot()

        for segment in root.findall("segment"):

            text_element = segment.find("text")

            if text_element is None:
                continue

            annotated_text = text_element.text

            if not annotated_text:
                continue

            tokens, labels = parse_annotated_text(
                annotated_text.strip()
            )

            if not tokens:
                continue

            if len(tokens) != len(labels):
                print("Token/label mismatch!")
                continue

            examples.append({
                "tokens": tokens,
                "ner_tags": labels
            })

    return examples


def save_jsonl(data, filename):

    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:

        for example in data:
            f.write(
                json.dumps(example, ensure_ascii=False)
                + "\n"
            )


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    examples = load_dataset()

    print("ATCO2 NER Preprocessing")
    print("----------------------")

    print(f"Total examples: {len(examples)}")

    # Shuffle before splitting
    random.shuffle(examples)

    total = len(examples)

    train_end = int(total * 0.80)
    validation_end = int(total * 0.90)

    train = examples[:train_end]

    validation = examples[
        train_end:validation_end
    ]

    test = examples[
        validation_end:
    ]

    save_jsonl(train, "train.jsonl")
    save_jsonl(validation, "validation.jsonl")
    save_jsonl(test, "test.jsonl")

    print()
    print("Dataset split:")
    print(f"Train:      {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Test:       {len(test)}")

    # Count labels
    label_counts = Counter()

    for example in examples:
        label_counts.update(example["ner_tags"])

    print()
    print("BIO label counts:")

    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count}")

    # Show examples
    print()
    print("Example:")
    print("Tokens:")
    print(examples[0]["tokens"])

    print()
    print("Labels:")
    print(examples[0]["ner_tags"])


if __name__ == "__main__":
    main()