
# ATC-NER

Named Entity Recognition for Air Traffic Control communication using the **ATCO2 corpus** and a custom hybrid dataset, comparing a rule-based baseline with a fine-tuned DistilBERT transformer model.

## Project Overview

Air traffic control (ATC) communication contains specialized aviation language, including aircraft callsigns, commands, altitudes, headings, runway numbers, and other numerical values.

The goal of this project is to investigate how accurately Natural Language Processing (NLP) models can recognize aviation-specific named entities in pilot-air traffic controller communication. We also investigate whether additional synthetic training data can improve model performance.

The project focuses on three entity types:

- **CALLSIGN** - Aircraft identifiers
- **COMMAND** - Air traffic control instructions
- **VALUE** - Numerical or aviation-specific values

The project compares three approaches:

1. A rule-based baseline using aviation terminology and text patterns.
2. DistilBERT trained on real ATCO2 communications.
3. DistilBERT trained on a hybrid dataset containing real and synthetic communications.

## Dataset

### Original ATCO2 Dataset

This project uses the **ATCO2 Air Traffic Control Communications Corpus**.

The original dataset can be obtained from:

https://www.atco2.org/data

Download the **ATCO2 1-hour test dataset and its NER/XML annotations**.

This project uses the text transcripts and XML annotations rather than the audio recordings.

After downloading and extracting the annotations, place the XML files in:

```text
data/atco2_1h/
```

The original dataset contains:

| Description | Count |
| --- | ---: |
| XML files | 560 |
| Communication segments | 877 |
| CALLSIGN entities | 795 |
| COMMAND entities | 840 |
| VALUE entities | 1098 |
| Total entities | 2733 |

### Hybrid Dataset

To investigate the effect of additional training data, we created a hybrid dataset containing 10,000 ATC utterances.

| Data Source | Utterances | Percentage |
| --- | ---: | ---: |
| Real ATCO2 | 877 | 8.77% |
| Synthetic | 9123 | 91.23% |
| Total | 10000 | 100% |

The synthetic communications were created with assistance from ChatGPT using structured aviation communication patterns, including altitude changes, heading instructions, frequency changes, speed adjustments, and runway instructions.

Each example contains word-level tokens and corresponding BIO annotations.

The hybrid dataset files are located in:

```text
hybrid_data/
```

The validation and test sets contain only real ATCO2 communications. Synthetic examples are used exclusively during training.

### Dataset Splits

| Dataset | Training | Validation | Testing |
| --- | ---: | ---: | ---: |
| Original ATCO2 | 701 | 88 | 88 |
| Real-only | 570 | 132 | 175 |
| Hybrid | 9693 | 132 | 175 |

The real-only and hybrid experiments use the same validation and test sets to provide a consistent comparison.

## Project Structure

```text
atc-ner/
├── data/
│   ├── atco2_1h/
│   └── processed/
│       ├── train.jsonl
│       ├── validation.jsonl
│       └── test.jsonl
│
├── hybrid_data/
│   ├── dataset.jsonl
│   ├── metadata.json
│   ├── data_readme
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── models/
│   ├── distilbert-atc-ner/
│   ├── distilbert-atc-ner-real-only/
│   └── distilbert-atc-ner-hybrid/
│
├── results/
│   ├── baseline_results.txt
│   ├── distilbert_results.txt
│   ├── error_analysis.txt
│   ├── real-only/
│   └── hybrid/
│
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

The raw ATCO2 files and trained model weights are excluded from GitHub through `.gitignore`. The model directories are created during training.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/elizabeth-e-rodriguez/atc-ner.git
cd atc-ner
```

### 2. Install Dependencies

Make sure Python is installed.

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

An internet connection is required when downloading the pretrained DistilBERT model for the first time.

## Running the Experiments

The implementation supports three dataset options:

| Option | Description |
| --- | --- |
| `original` | Original ATCO2 dataset partition |
| `real-only` | Real ATCO2 examples from the new partition |
| `hybrid` | Real and synthetic training examples |

All commands should be executed from the root directory of the repository.

## Experiment 1: Original ATCO2 Dataset

### Step 1: Explore the Dataset

After placing the XML files in `data/atco2_1h/`, run:

```bash
python src/explore_data.py
```

This script examines the XML annotations and reports basic dataset statistics.

### Step 2: Preprocess the Dataset

```bash
python src/preprocess.py
```

The preprocessing script converts the original XML annotations into word-level BIO labels.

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

The seven BIO labels are:

```text
O
B-CALLSIGN
I-CALLSIGN
B-COMMAND
I-COMMAND
B-VALUE
I-VALUE
```

The processed files are saved in:

```text
data/processed/train.jsonl
data/processed/validation.jsonl
data/processed/test.jsonl
```

### Step 3: Run the Rule-Based Baseline

```bash
python src/baseline.py --dataset original
```

The baseline uses aviation terminology, command words, spoken numbers, value indicators, and the NATO phonetic alphabet.

### Step 4: Train and Evaluate DistilBERT

```bash
python src/train_distilbert.py --dataset original
```

The script downloads the pretrained DistilBERT model, fine-tunes it, and evaluates its performance on the test set.

The trained model is saved in:

```text
models/distilbert-atc-ner/
```

### Step 5: Run Error Analysis

```bash
python src/error_analysis.py --dataset original
```

This loads the saved model and examines incorrect BIO predictions.

## Experiment 2: Real-only and Hybrid Datasets

This experiment investigates whether additional synthetic training examples improve DistilBERT's performance.

The prepared JSONL files are located in `hybrid_data/`. If these files are available, the original XML preprocessing step does not need to be repeated.

### Step 1: Run the Rule-Based Baseline

```bash
python src/baseline.py --dataset hybrid
```

The baseline is evaluated on the shared test set containing 175 real-world ATC utterances.

### Step 2: Train the Real-only Model

```bash
python src/train_distilbert.py --dataset real-only
```

This option filters the training dataset to include only examples with the source `atco2`.

The dataset contains:

```text
Training:    570 examples
Validation:  132 examples
Testing:     175 examples
```

The trained model is saved in:

```text
models/distilbert-atc-ner-real-only/
```

### Step 3: Train the Hybrid Model

```bash
python src/train_distilbert.py --dataset hybrid
```

This option uses both real and synthetic training examples.

The dataset contains:

```text
Training:    9693 examples
Validation:   132 examples
Testing:      175 examples
```

The trained model is saved in:

```text
models/distilbert-atc-ner-hybrid/
```

### Step 4: Run Error Analysis

For the real-only model:

```bash
python src/error_analysis.py --dataset real-only
```

For the hybrid model:

```bash
python src/error_analysis.py --dataset hybrid
```

The error analysis scripts load the corresponding saved models and evaluate them on the shared real-world test set.

The output includes:

- Number of test utterances
- Number of utterances containing errors
- Errors grouped by entity category
- Most common BIO label confusions

## Testing Saved Models

If the models have already been trained and saved locally, training does not need to be repeated.

Run the corresponding error analysis command to generate predictions on the test dataset.

Original model:

```bash
python src/error_analysis.py --dataset original
```

Real-only model:

```bash
python src/error_analysis.py --dataset real-only
```

Hybrid model:

```bash
python src/error_analysis.py --dataset hybrid
```

Since trained model weights are not included in the repository, users cloning the repository for the first time must train the desired model before running error analysis.

The training script also automatically evaluates the model on the test set and reports precision, recall, F1-score, and entity-level performance.

## Training Configuration

Both DistilBERT models in Experiment 2 use the same training configuration.

| Parameter | Value |
| --- | --- |
| Pretrained model | distilbert-base-uncased |
| Transformer layers | 6 |
| Attention heads | 12 |
| Hidden dimension | 768 |
| Output labels | 7 |
| Epochs | 5 |
| Learning rate | 2e-5 |
| Training batch size | 8 |
| Evaluation batch size | 8 |
| Weight decay | 0.01 |
| Evaluation frequency | Every epoch |
| Model selection | Validation F1-score |

The models can be trained using a CPU. A compatible GPU is recommended for faster training, particularly when using the hybrid dataset.

The real-only model required approximately 8 minutes to train on a CPU. Training the hybrid model requires considerably more time because it contains approximately 17 times as many training examples.

## Experimental Results

### Experiment 1: Original ATCO2 Dataset

Both approaches were evaluated on 88 real-world test utterances.

| Model | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: |
| Rule-Based Baseline | 0.2805 | 0.2480 | 0.2633 |
| DistilBERT | **0.7154** | **0.7440** | **0.7294** |

DistilBERT performance by entity type:

| Entity | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: |
| CALLSIGN | 0.8816 | 0.9054 | 0.8933 |
| COMMAND | 0.6506 | 0.6835 | 0.6667 |
| VALUE | 0.6436 | 0.6701 | 0.6566 |

DistilBERT substantially outperformed the rule-based baseline, with CALLSIGN achieving the highest F1-score.

### Experiment 2: Real-only and Hybrid Datasets

All three approaches were evaluated on the same 175 real-world test utterances.

| Model | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: |
| Rule-Based Baseline | 0.3634 | 0.3248 | 0.3430 |
| DistilBERT (Real-only) | **0.6332** | 0.6716 | **0.6518** |
| DistilBERT (Hybrid) | 0.6261 | **0.6789** | 0.6514 |

### Entity-Level F1 Scores

| Entity | Baseline | Real-only | Hybrid |
| --- | ---: | ---: | ---: |
| CALLSIGN | 0.5896 | 0.8527 | **0.8810** |
| COMMAND | 0.3385 | **0.5681** | 0.5539 |
| VALUE | 0.2265 | **0.5752** | 0.5726 |

The hybrid model improved callsign recognition and overall recall. However, the overall F1-score remained nearly unchanged compared with the real-only model.

The two experiments use different dataset partitions. Therefore, their overall scores should not be directly compared to measure the effect of synthetic data augmentation.

## Training Results

The real-only model was trained for five epochs.

| Epoch | Validation Loss | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.8076 | 0.4960 | 0.4684 | 0.4818 |
| 2 | 0.5605 | 0.6140 | 0.6684 | 0.6400 |
| 3 | 0.5056 | 0.6417 | 0.7165 | 0.6770 |
| 4 | 0.4737 | 0.6699 | 0.7089 | 0.6888 |
| 5 | 0.4748 | 0.6729 | 0.7241 | 0.6976 |

The highest validation F1-score was achieved during the fifth epoch.

## Error Analysis

The original experiment found that 50 out of 88 test utterances contained at least one incorrect BIO prediction.

The real-only and hybrid experiments produced the following results:

| Measurement | Real-only | Hybrid |
| --- | ---: | ---: |
| Test utterances | 175 | 175 |
| Utterances containing errors | 100 | 107 |
| Utterances without errors | 75 | 68 |
| CALLSIGN token errors | 30 | 31 |
| COMMAND token errors | 55 | 69 |
| VALUE token errors | 175 | 137 |
| Total entity token errors | 260 | 237 |

The entity token error counts exclude tokens originally labeled O.

The most common mistake in both models was predicting `I-VALUE` as `B-VALUE`. This indicates that the models recognized the correct entity category but struggled to identify its boundaries.

The hybrid model reduced VALUE token errors but produced more COMMAND errors and errors across more utterances.

## Results Directory

Experimental outputs are stored in:

```text
results/
```

Dataset-specific error analysis files are stored in:

```text
results/real-only/error_analysis.txt
results/hybrid/error_analysis.txt
```

The training script also reports its output file location after completing evaluation.

## Quick Start

To reproduce Experiment 2 using the prepared hybrid dataset, run the following commands:

```bash
python -m pip install -r requirements.txt

python src/baseline.py --dataset hybrid

python src/train_distilbert.py --dataset real-only

python src/error_analysis.py --dataset real-only

python src/train_distilbert.py --dataset hybrid

python src/error_analysis.py --dataset hybrid
```

To view the available dataset options:

```bash
python src/baseline.py --help
python src/train_distilbert.py --help
python src/error_analysis.py --help
```

## Findings

The results demonstrate that DistilBERT is more effective than the rule-based baseline for recognizing aviation-specific named entities on the evaluated datasets.

CALLSIGN was the highest-performing entity category, while COMMAND and VALUE remained more challenging.

Increasing the training dataset from 570 to 9693 examples did not improve the overall F1-score. However, the hybrid model improved callsign recognition and reduced VALUE token errors.

These findings suggest that the quality, diversity, and realism of training examples are important considerations alongside dataset size.

Additional experiments with different random seeds would be needed to determine whether the small performance differences are consistent.

## Limitations and Future Work

The original dataset contains a limited number of real-world ATC communications. Synthetic examples may not fully represent the variations, interruptions, and unusual expressions found in actual aviation communication.

Future work includes collecting more real-world data, improving synthetic communication patterns, reviewing annotation quality, and exploring other transformer models.

This project is intended for research and educational purposes only. It is not designed for operational air traffic control use.

## AI Use

ChatGPT was used to assist with generating synthetic ATC utterances and their corresponding BIO annotations for the hybrid dataset. It was also used to support code development, debugging, technical explanations, and report preparation.


## Contributors

- **Elizabeth Rodriguez** - Data preprocessing, DistilBERT implementation, model training, evaluation, error analysis, and report preparation.
- **Arushi Tewari** - Rule-based baseline development, hybrid dataset preparation, and hybrid model implementation.

## References

- ATCO2 Project. *ATCO2 Air Traffic Control Communications Dataset.*

  https://www.atco2.org/data

- Zuluaga-Gomez, J., et al. *ATCO2 Corpus: A Large-Scale Dataset for Research on Automatic Speech Recognition and Natural Language Understanding of Air Traffic Control Communications.*

- Zuluaga-Gomez, J., et al. *Lessons Learned in ATCO2: 5000 Hours of Air Traffic Control Communications for Robust Automatic Speech Recognition and Understanding.*

- Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.*

  https://arxiv.org/abs/1910.01108

- Devlin, J., Chang, M. W., Lee, K., and Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.*

  https://aclanthology.org/N19-1423/

- Hugging Face Transformers.

  https://huggingface.co/docs/transformers/

- Seqeval: Sequence Labeling Evaluation.

  https://github.com/chakki-works/seqeval
