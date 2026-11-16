# ATC-NER

Named Entity Recognition for Air Traffic Control communication using the **ATCO2 corpus**, comparing a rule-based baseline with a transformer-based NLP model.

## Project Overview

Air traffic control (ATC) communication contains specialized aviation language, including aircraft callsigns, commands, altitudes, headings, runway numbers, and other numerical values.

The goal of this project is to investigate how accurately Natural Language Processing (NLP) models can recognize aviation-specific named entities in pilot-air traffic controller communication.

The project focuses on three entity types:

- **CALLSIGN** - aircraft callsigns
- **COMMAND** - air traffic control commands
- **VALUE** - numerical or aviation-specific values

Two approaches are compared:

1. A simple rule-based baseline using aviation terminology and text patterns
2. A fine-tuned **DistilBERT** transformer model for token classification

## Dataset

This project uses the **ATCO2 Air Traffic Control Communications Corpus**.

The dataset is not included directly in this repository. It can be obtained from the official ATCO2 website:

https://www.atco2.org/data

For this project, download the **ATCO2 1-hour test dataset and its NER/XML annotations**.

The project uses the text transcripts and XML annotations rather than the audio recordings.

After downloading and extracting the annotation data, place the XML files in:

```text
data/atco2_1h/
```

The expected project structure is:

```text
atc-ner/
├── data/
│   ├── atco2_1h/
│   │   ├── example1.xml
│   │   ├── example2.xml
│   │   └── ...
│   └── processed/
│
├── models/
├── results/
├── src/
│   ├── explore_data.py
│   ├── preprocess.py
│   ├── baseline.py
│   ├── train_distilbert.py
│   └── error_analysis.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

The raw ATCO2 dataset and trained model files are excluded from GitHub through `.gitignore`.

## Installation

Clone the repository:

```bash
git clone https://github.com/elizabeth-e-rodriguez/atc-ner.git
cd atc-ner
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## 1. Explore the ATCO2 Data

After placing the XML files in `data/atco2_1h/`, run:

```bash
python src/explore_data.py
```

This script examines the XML annotations and reports basic dataset information.

For the dataset used in this project:

```text
XML files: 560
Segments: 877

CALLSIGN entities: 795
COMMAND entities: 840
VALUE entities: 1098
```

## 2. Preprocess the Dataset

Run:

```bash
python src/preprocess.py
```

The preprocessing script converts the original ATCO2 inline annotations into BIO Named Entity Recognition labels.

For example:

```text
Ryanair    B-CALLSIGN
Seven      I-CALLSIGN
Three      I-CALLSIGN
Alpha      I-CALLSIGN
Hotel      I-CALLSIGN

turn       B-COMMAND
left       I-COMMAND
heading    I-COMMAND

three      B-VALUE
six        I-VALUE
zero       I-VALUE
```

The labels used are:

```text
O
B-CALLSIGN
I-CALLSIGN
B-COMMAND
I-COMMAND
B-VALUE
I-VALUE
```

The processed dataset is divided into:

```text
Training:    701 examples
Validation:   88 examples
Test:         88 examples
```

The resulting files are saved in:

```text
data/processed/train.jsonl
data/processed/validation.jsonl
data/processed/test.jsonl
```

## 3. Run the Rule-Based Baseline

Run:

```bash
python src/baseline.py
```

The baseline uses simple aviation terminology and text patterns, including command words, spoken numbers, value indicators, and the NATO phonetic alphabet.

The baseline achieved:

| Metric | Score |
| --- | ---: |
| Precision | 0.2805 |
| Recall | 0.2480 |
| F1 Score | 0.2633 |

## 4. Train DistilBERT

Run:

```bash
python src/train_distilbert.py
```

The script downloads the pretrained `distilbert-base-uncased` model and fine-tunes it on the ATCO2 NER training data.

The model is trained for **5 epochs** and evaluated using the validation set after each epoch.

The best model is saved to:

```text
models/distilbert-atc-ner/
```

## 5. DistilBERT Results

The trained DistilBERT model achieved the following results on the test set:

| Model | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: |
| Rule-Based Baseline | 0.2805 | 0.2480 | 0.2633 |
| DistilBERT | **0.7154** | **0.7440** | **0.7294** |

DistilBERT performance by entity type:

| Entity | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: |
| CALLSIGN | 0.8816 | 0.9054 | **0.8933** |
| COMMAND | 0.6506 | 0.6835 | **0.6667** |
| VALUE | 0.6436 | 0.6701 | **0.6566** |

DistilBERT substantially outperformed the rule-based baseline. Callsigns were recognized most accurately, while commands and values were more difficult.

## 6. Error Analysis

Run:

```bash
python src/error_analysis.py
```

This loads the saved DistilBERT model and examines incorrect predictions on the test set.

The initial analysis found:

```text
Test sentences: 88
Sentences containing errors: 50

Errors by gold entity:
VALUE: 59
COMMAND: 20
CALLSIGN: 12
```

A common challenge was distinguishing callsigns from numerical values. Spoken numbers can represent aircraft callsigns, headings, altitudes, runway numbers, frequencies, or other aviation values depending on the surrounding context.

Some errors were also BIO boundary errors, where the model correctly recognized the entity category but incorrectly predicted whether a token was at the beginning or inside of the entity.

## Results

Experiment results are stored in:

```text
results/
├── baseline_results.txt
├── distilbert_results.txt
└── error_analysis.txt
```

## Current Findings

The preliminary results show that a pretrained transformer model is much more effective than a simple rule-based approach for recognizing aviation-specific named entities.

The rule-based model achieved an F1 score of **0.2633**, compared with **0.7294** for DistilBERT.

The results also show that **CALLSIGN** entities were the easiest for DistilBERT to recognize, while **VALUE** and **COMMAND** entities were more challenging. Numerical sequences were particularly difficult because their meaning depends heavily on the surrounding ATC context.

## References

ATCO2 Project. *ATCO2 Air Traffic Control Communications Dataset.*

https://www.atco2.org/data

Zuluaga-Gomez, J., et al. *ATCO2 Corpus: A Large-Scale Dataset for Research on Automatic Speech Recognition and Natural Language Understanding of Air Traffic Control Communications.*

Zuluaga-Gomez, J., et al. *Lessons Learned in ATCO2: 5000 Hours of Air Traffic Control Communications for Robust Automatic Speech Recognition and Understanding.*
