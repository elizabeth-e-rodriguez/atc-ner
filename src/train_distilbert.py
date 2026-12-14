import json
import os
import numpy as np
import torch
import argparse

from datasets import Dataset
from seqeval.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer
)


MODEL_NAME = "distilbert-base-uncased"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    choices=["original", "real-only", "hybrid"],
    default="original"
)

args = parser.parse_args()

if args.dataset == "original":
    DATA_DIR = "data/processed"
    OUTPUT_DIR = "models/distilbert-atc-ner"
else:
    DATA_DIR = "hybrid_data"
    OUTPUT_DIR = f"models/distilbert-atc-ner-{args.dataset}"

TRAIN_FILE = f"{DATA_DIR}/train.jsonl"
VALIDATION_FILE = f"{DATA_DIR}/validation.jsonl"
TEST_FILE = f"{DATA_DIR}/test.jsonl"

RESULTS_DIR = f"results/{args.dataset}"


LABEL_LIST = [
    "O",
    "B-CALLSIGN",
    "I-CALLSIGN",
    "B-COMMAND",
    "I-COMMAND",
    "B-VALUE",
    "I-VALUE"
]

label2id = {
    label: i
    for i, label in enumerate(LABEL_LIST)
}

id2label = {
    i: label
    for label, i in label2id.items()
}


def load_jsonl(path):
    examples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line))

    return examples


def prepare_dataset(path):
    data = load_jsonl(path)

    if args.dataset == "real-only":
        data = [
            example for example in data
            if example.get("source") == "atco2"
        ]

    if not data:
        raise ValueError(f"No examples found in {path}")

    return Dataset.from_dict({
        "tokens": [
            example["tokens"]
            for example in data
        ],
        "ner_tags": [
            [
                label2id[label]
                for label in example["ner_tags"]
            ]
            for example in data
        ]
    })


print(f"Loading {args.dataset} dataset...")
print(f"Training file: {TRAIN_FILE}")
print(f"Validation file: {VALIDATION_FILE}")
print(f"Testing file: {TEST_FILE}")

train_dataset = prepare_dataset(TRAIN_FILE)
validation_dataset = prepare_dataset(VALIDATION_FILE)
test_dataset = prepare_dataset(TEST_FILE)

print(f"Train examples: {len(train_dataset)}")
print(f"Validation examples: {len(validation_dataset)}")
print(f"Test examples: {len(test_dataset)}")


print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


def tokenize_and_align_labels(examples):

    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True
    )

    all_labels = []

    for batch_index, labels in enumerate(
        examples["ner_tags"]
    ):

        word_ids = tokenized_inputs.word_ids(
            batch_index=batch_index
        )

        previous_word_id = None
        label_ids = []

        for word_id in word_ids:

            # Special tokens such as [CLS] and [SEP]
            if word_id is None:
                label_ids.append(-100)

            # First subword gets the original label
            elif word_id != previous_word_id:
                label_ids.append(
                    labels[word_id]
                )

            # Additional subwords are ignored in loss
            else:
                label_ids.append(-100)

            previous_word_id = word_id

        all_labels.append(label_ids)

    tokenized_inputs["labels"] = all_labels

    return tokenized_inputs


print("Tokenizing datasets...")

tokenized_train = train_dataset.map(
    tokenize_and_align_labels,
    batched=True
)

tokenized_validation = validation_dataset.map(
    tokenize_and_align_labels,
    batched=True
)

tokenized_test = test_dataset.map(
    tokenize_and_align_labels,
    batched=True
)


data_collator = DataCollatorForTokenClassification(
    tokenizer=tokenizer
)


print("\nLoading DistilBERT...")

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABEL_LIST),
    id2label=id2label,
    label2id=label2id
)


def compute_metrics(prediction_output):

    predictions, labels = prediction_output

    predictions = np.argmax(
        predictions,
        axis=2
    )

    true_predictions = []
    true_labels = []

    for prediction, label in zip(
        predictions,
        labels
    ):

        sentence_predictions = []
        sentence_labels = []

        for predicted_id, label_id in zip(
            prediction,
            label
        ):

            if label_id == -100:
                continue

            sentence_predictions.append(
                id2label[int(predicted_id)]
            )

            sentence_labels.append(
                id2label[int(label_id)]
            )

        true_predictions.append(
            sentence_predictions
        )

        true_labels.append(
            sentence_labels
        )

    return {
        "precision": precision_score(
            true_labels,
            true_predictions
        ),
        "recall": recall_score(
            true_labels,
            true_predictions
        ),
        "f1": f1_score(
            true_labels,
            true_predictions
        )
    }


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    learning_rate=2e-5,

    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    num_train_epochs=5,

    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    logging_steps=20,

    save_total_limit=2,

    report_to="none"
)


trainer = Trainer(
    model=model,
    args=training_args,

    train_dataset=tokenized_train,
    eval_dataset=tokenized_validation,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics
)


print("\nTraining DistilBERT...")
print("----------------------")

trainer.train()


print("\nEvaluating on test set...")
print("-------------------------")

test_output = trainer.predict(
    tokenized_test
)

predictions = np.argmax(
    test_output.predictions,
    axis=2
)

labels = test_output.label_ids

true_predictions = []
true_labels = []

for prediction, label in zip(
    predictions,
    labels
):

    sentence_predictions = []
    sentence_labels = []

    for predicted_id, label_id in zip(
        prediction,
        label
    ):

        if label_id == -100:
            continue

        sentence_predictions.append(
            id2label[int(predicted_id)]
        )

        sentence_labels.append(
            id2label[int(label_id)]
        )

    true_predictions.append(
        sentence_predictions
    )

    true_labels.append(
        sentence_labels
    )


precision = precision_score(
    true_labels,
    true_predictions
)

recall = recall_score(
    true_labels,
    true_predictions
)

f1 = f1_score(
    true_labels,
    true_predictions
)


print("\nDistilBERT Test Results")
print("-----------------------")

print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print()
print("Entity-Level Results")
print("--------------------")

report = classification_report(
    true_labels,
    true_predictions,
    digits=4
)

print(report)


# Save results
os.makedirs(RESULTS_DIR, exist_ok=True)

with open(
    os.path.join(
        RESULTS_DIR,
        "distilbert_results.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write("DistilBERT ATCO2 NER Results\n")
    f.write("===========================\n\n")

    f.write(
        f"Precision: {precision:.4f}\n"
    )

    f.write(
        f"Recall: {recall:.4f}\n"
    )

    f.write(
        f"F1 Score: {f1:.4f}\n\n"
    )

    f.write(report)


# Save final model
trainer.save_model(OUTPUT_DIR)

tokenizer.save_pretrained(OUTPUT_DIR)

print(
    f"\nModel saved to: {OUTPUT_DIR}"
)

print(
    "Results saved to: "
    "results/distilbert_results.txt"
)