import json
import os
from collections import Counter
import argparse
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    choices=["original", "real-only", "hybrid"],
    default="original"
)

args = parser.parse_args()

if args.dataset == "original":
    MODEL_DIR = "models/distilbert-atc-ner"
    TEST_FILE = "data/processed/test.jsonl"
else:
    MODEL_DIR = f"models/distilbert-atc-ner-{args.dataset}"
    TEST_FILE = "hybrid_data/test.jsonl"

OUTPUT_FILE = f"results/{args.dataset}/error_analysis.txt"

LABEL_LIST = [
    "O",
    "B-CALLSIGN",
    "I-CALLSIGN",
    "B-COMMAND",
    "I-COMMAND",
    "B-VALUE",
    "I-VALUE",
]

label2id = {
    label: i for i, label in enumerate(LABEL_LIST)
}

id2label = {
    i: label for label, i in label2id.items()
}


def load_jsonl(path):
    examples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line))

    return examples


raw_test = load_jsonl(TEST_FILE)

test_dataset = Dataset.from_dict({
    "tokens": [
        example["tokens"]
        for example in raw_test
    ],
    "ner_tags": [
        [
            label2id[label]
            for label in example["ner_tags"]
        ]
        for example in raw_test
    ],
})


print("Loading saved DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_DIR
)


def tokenize_and_align_labels(examples):

    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
    )

    all_labels = []

    for batch_index, labels in enumerate(
        examples["ner_tags"]
    ):

        word_ids = tokenized.word_ids(
            batch_index=batch_index
        )

        previous_word_id = None
        label_ids = []

        for word_id in word_ids:

            if word_id is None:
                label_ids.append(-100)

            elif word_id != previous_word_id:
                label_ids.append(labels[word_id])

            else:
                label_ids.append(-100)

            previous_word_id = word_id

        all_labels.append(label_ids)

    tokenized["labels"] = all_labels

    return tokenized


tokenized_test = test_dataset.map(
    tokenize_and_align_labels,
    batched=True,
)


data_collator = DataCollatorForTokenClassification(
    tokenizer=tokenizer
)


training_args = TrainingArguments(
    output_dir="models/error-analysis-temp",
    per_device_eval_batch_size=8,
    report_to="none",
)


trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
)


print("Running predictions...")

output = trainer.predict(tokenized_test)

predictions = np.argmax(
    output.predictions,
    axis=2,
)

labels = output.label_ids


# ---------------------------------------
# Recover word-level predictions
# ---------------------------------------

all_predictions = []

for prediction, label in zip(
    predictions,
    labels,
):

    sentence_predictions = []

    for predicted_id, label_id in zip(
        prediction,
        label,
    ):

        if label_id == -100:
            continue

        sentence_predictions.append(
            id2label[int(predicted_id)]
        )

    all_predictions.append(
        sentence_predictions
    )


# ---------------------------------------
# Find errors
# ---------------------------------------

error_counts = Counter()
entity_error_counts = Counter()
error_examples = []


def get_entity(label):

    if label == "O":
        return "O"

    return label.split("-", 1)[1]


for example, predictions in zip(
    raw_test,
    all_predictions,
):

    tokens = example["tokens"]
    gold_labels = example["ner_tags"]

    sentence_errors = []

    for token, gold, predicted in zip(
        tokens,
        gold_labels,
        predictions,
    ):

        if gold != predicted:

            error_counts[
                (gold, predicted)
            ] += 1

            gold_entity = get_entity(gold)
            predicted_entity = get_entity(predicted)

            if gold_entity != "O":
                entity_error_counts[
                    gold_entity
                ] += 1

            sentence_errors.append({
                "token": token,
                "gold": gold,
                "predicted": predicted,
            })

    if sentence_errors:

        error_examples.append({
            "sentence": " ".join(tokens),
            "errors": sentence_errors,
        })


# ---------------------------------------
# Print summary
# ---------------------------------------

print()
print("DistilBERT Error Analysis")
print("-------------------------")

print(
    f"Test sentences: {len(raw_test)}"
)

print(
    f"Sentences containing errors: "
    f"{len(error_examples)}"
)

print()
print("Errors by gold entity:")

for entity, count in (
    entity_error_counts.most_common()
):
    print(f"{entity}: {count}")


print()
print("Most common label confusions:")

for (gold, predicted), count in (
    error_counts.most_common(10)
):
    print(
        f"{gold:15} -> "
        f"{predicted:15} "
        f"{count}"
    )


# ---------------------------------------
# Save examples
# ---------------------------------------

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "DistilBERT ATCO2 Error Analysis\n"
    )

    f.write(
        "================================\n\n"
    )

    f.write(
        f"Test sentences: {len(raw_test)}\n"
    )

    f.write(
        "Sentences containing errors: "
        f"{len(error_examples)}\n\n"
    )

    f.write("Errors by gold entity:\n")

    for entity, count in (
        entity_error_counts.most_common()
    ):
        f.write(
            f"{entity}: {count}\n"
        )

    f.write(
        "\nMost common label confusions:\n"
    )

    for (gold, predicted), count in (
        error_counts.most_common(10)
    ):
        f.write(
            f"{gold} -> {predicted}: "
            f"{count}\n"
        )

    f.write(
        "\n\nExample Errors\n"
    )

    f.write(
        "==============\n"
    )

    for number, example in enumerate(
        error_examples[:20],
        start=1,
    ):

        f.write(
            f"\nExample {number}\n"
        )

        f.write(
            f"Sentence: "
            f"{example['sentence']}\n"
        )

        for error in example["errors"]:

            f.write(
                f"  {error['token']}: "
                f"gold={error['gold']}, "
                f"predicted="
                f"{error['predicted']}\n"
            )


print()
print(
    f"Saved error analysis to "
    f"{OUTPUT_FILE}"
)