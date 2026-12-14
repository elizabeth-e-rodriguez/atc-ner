import json
import os
import re
import argparse

from seqeval.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    choices=["original", "real-only", "hybrid"],
    default="original"
)

args = parser.parse_args()

if args.dataset in ["hybrid", "real-only"]:
    TEST_FILE = "hybrid_data/test.jsonl"
else:
    TEST_FILE = "data/processed/test.jsonl"


# Common ATC command words
COMMAND_WORDS = {
    "climb",
    "descend",
    "turn",
    "maintain",
    "contact",
    "cleared",
    "hold",
    "continue",
    "proceed",
    "report",
    "reduce",
    "increase",
    "expedite",
    "squawk",
    "taxi",
    "line",
    "wait",
    "cross",
    "stop"
}


# Words commonly associated with ATC numerical values
VALUE_WORDS = {
    "level",
    "flight",
    "heading",
    "runway",
    "degrees",
    "knots",
    "feet",
    "altitude",
    "speed",
    "frequency"
}


# Spoken numbers commonly found in ATC communication
NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "hundred",
    "thousand"
}


# NATO phonetic alphabet
PHONETIC_ALPHABET = {
    "alpha",
    "alfa",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliett",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "x-ray",
    "xray",
    "yankee",
    "zulu"
}


def load_jsonl(path):
    data = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))

    return data


def clean_token(token):
    """Lowercase token and remove basic punctuation."""
    return re.sub(r"[^\w-]", "", token.lower())


def predict(tokens):
    """
    Simple rule-based NER baseline.

    Returns one BIO label for every token.
    """

    labels = ["O"] * len(tokens)

    cleaned = [clean_token(token) for token in tokens]

    # --------------------------------------------------
    # Rule 1: Commands
    # --------------------------------------------------

    for i, token in enumerate(cleaned):

        if token in COMMAND_WORDS:

            labels[i] = "B-COMMAND"

            # Capture a small command phrase following
            # the initial command word.
            j = i + 1

            while (
                j < len(tokens)
                and j <= i + 2
                and cleaned[j] not in NUMBER_WORDS
                and cleaned[j] not in VALUE_WORDS
                and labels[j] == "O"
            ):
                labels[j] = "I-COMMAND"
                j += 1

    # --------------------------------------------------
    # Rule 2: Values
    # --------------------------------------------------

    for i, token in enumerate(cleaned):

        # Number sequences
        if token in NUMBER_WORDS and labels[i] == "O":

            labels[i] = "B-VALUE"

            j = i + 1

            while (
                j < len(tokens)
                and cleaned[j] in NUMBER_WORDS
                and labels[j] == "O"
            ):
                labels[j] = "I-VALUE"
                j += 1

        # Aviation value indicator
        elif token in VALUE_WORDS and labels[i] == "O":

            labels[i] = "B-VALUE"

            j = i + 1

            while (
                j < len(tokens)
                and j <= i + 4
                and (
                    cleaned[j] in NUMBER_WORDS
                    or cleaned[j] in VALUE_WORDS
                )
                and labels[j] == "O"
            ):
                labels[j] = "I-VALUE"
                j += 1

    # --------------------------------------------------
    # Rule 3: Callsigns
    # --------------------------------------------------

    for i, token in enumerate(cleaned):

        if token in PHONETIC_ALPHABET and labels[i] == "O":

            start = i

            # Move backward if the previous token looks
            # like part of the callsign.
            while (
                start > 0
                and (
                    cleaned[start - 1] in PHONETIC_ALPHABET
                    or cleaned[start - 1] in NUMBER_WORDS
                )
                and labels[start - 1] == "O"
            ):
                start -= 1

            end = i + 1

            # Move forward through phonetic alphabet /
            # number words.
            while (
                end < len(tokens)
                and (
                    cleaned[end] in PHONETIC_ALPHABET
                    or cleaned[end] in NUMBER_WORDS
                )
                and labels[end] == "O"
            ):
                end += 1

            if end - start >= 2:

                labels[start] = "B-CALLSIGN"

                for j in range(start + 1, end):
                    labels[j] = "I-CALLSIGN"

    return labels


def main():

    if not os.path.exists(TEST_FILE):
        print(f"Could not find {TEST_FILE}")
        return

    test_data = load_jsonl(TEST_FILE)

    true_labels = []
    predicted_labels = []

    for example in test_data:

        tokens = example["tokens"]
        gold = example["ner_tags"]

        prediction = predict(tokens)

        true_labels.append(gold)
        predicted_labels.append(prediction)

    print(f"ATCO2 Rule-Based Baseline ({args.dataset})")
    print(f"Dataset path: {TEST_FILE}")
    print("-------------------------")
    print(f"Test examples: {len(test_data)}")

    print()
    print("Overall Results")
    print("-------------------------")

    precision = precision_score(true_labels, predicted_labels)
    recall = recall_score(true_labels, predicted_labels)
    f1 = f1_score(true_labels, predicted_labels)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print()
    print("Entity-Level Results")
    print("-------------------------")

    print(
        classification_report(
            true_labels,
            predicted_labels,
            digits=4
        )
    )

    # --------------------------------------------------
    # Show a few predictions
    # --------------------------------------------------

    print()
    print("Example Predictions")
    print("-------------------------")

    for example in test_data[:3]:

        tokens = example["tokens"]
        gold = example["ner_tags"]
        prediction = predict(tokens)

        print()

        for token, true, pred in zip(
            tokens,
            gold,
            prediction
        ):
            print(
                f"{token:20} "
                f"true={true:15} "
                f"pred={pred}"
            )


if __name__ == "__main__":
    main()