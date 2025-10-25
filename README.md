# Chess Puzzle Difficulty Predictor

**FedCSIS 2025 Challenge Submission** | Team: Feiwyth(Damian Kuraś) | 🥉 10th Place | 🥈 2nd Place (Uncertainty Quantification)

Link to competition [website](https://knowledgepit.ai/predicting-chess-puzzle-difficulty-2/)

## Overview

This repository contains a deep learning solution for predicting chess puzzle difficulty ratings using convolutional neural networks. The model combines board position analysis with multiple feature engineering approaches including Stockfish chess engine analysis, Maia-2 human-like neural network chess model predictions, and tactical pattern recognition.

This approach achieved **10th place** in the FedCSIS 2025 Challenge: Predicting Chess Puzzle Difficulty - Second Edition with a mean squared error (MSE) of **70.7K**, my approach to uncertainty quantification secured **2nd place in the Additional Mask Competition** with MSE reduction to **59.3K**.

## Table of Contents

- [Approach](#approach)
- [Installation & Setup](#installation--setup)
- [Technologies](#technologies)
- [Dataset](#dataset)
- [Usage](#usage)
- [Acknowledgments](#acknowledgments)

## Approach

### Chess Puzzle rating prediction

The main competition task was to predict chess puzzle ratings based on FEN (board position), solution moves, and metadata. The submission used CNN model version 8, which includes:

- Multi-scale convolution block
- Chess-specific residual blocks with attack masks
- Feature-wise Linear Modulation (FiLM) for color conditioning
- Auxiliary feature fusion (Stockfish, Maia-2, tactical patterns)

### Uncertainty Quantification (Additional Mask Competition)

After main competition participants were challenged to select 10% of puzzles where the model was most uncertain such that replacing these predictions with ground truth would maximize MSE reduction.

**Methodology**: Four additional models were trained using different random initialization seeds. All five models performed 100 predictions per puzzle with dropout enabled (p=0.3). Variance across all 500 predictions was used as the uncertainty score to generate the final mask.

## Installation & Setup

### Prerequisites

- Competition dataset
- Stockfish chess engine 17.1
- Anaconda or Miniconda

#### Dataset

The FedCSIS 2025 Challenge datasets are available from [KnowledgePit.ai](https://knowledgepit.ai/predicting-chess-puzzle-difficulty-2/):

1. Download training dataset: `training_data_02_01.csv`
2. Download test dataset (optional): `testing_data_cropped.csv`

Place them in the `data/raw/` directory:

```
data/
├── raw/
│   ├── training_data_02_01.csv
│   └── testing_data_cropped.csv
└── processed/
```

#### Engines

Download [Stockfish 17.1](https://stockfishchess.org/) and update `ENGINE_PATH` in `features/config/engine_configs.py` to point to engine executable.

## Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/DamianKuras/chess-puzzle-rating-predictor
cd chess-puzzle-rating-predictor
```

### Step 2: Create Conda Environment

```bash
conda env create -f environment.yml
conda activate puzzle_predictor_env
```

## Technologies

This project uses:

- Pytorch 2.7.1
- Pytorch lightning 2.5.2
- Data processing: NumPy, Polars, scikit-learn
- Chess libraries: python-chess, Maia-2
- Storage: Zarr for processed features

## Dataset

### Dataset Structure

| Field name   | Field description                                                                                                                                                           | Field type | Example value                 |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- | ----------------------------- |
| PuzzleId     | Unique puzzle ID                                                                                                                                                            | string     | 00sHx                         |
| FEN          | Chess position description in Forsyth-Edwards Notation                                                                                                                      | string     | 8/8/8/4k3/8/4K3/8/8 w - - 0 1 |
| Moves        | Solution to puzzle using Pure coordinate notation where each move is separated by space                                                                                     | string     | e8d7 a2e6 d7d8 f7f8           |
| Success_prob | Predicted success probabilities representing chance of correctly solving a puzzle by a player of a given rating and type of rating (rapid or blitz) provided by organizers. | float      | 0.2640107                     |

## Usage

### Training Models

Train a model using the default CNN v8 architecture:

```bash
python -m scripts.train --model="cnn_v8"
```

View available models in the model registry.

### Making Predictions

Generate predictions on test data:

```bash
python -m scripts.predict --model="cnn_v8"
```

## License

MIT License. See `LICENSE` file.

## Acknowledgments

- FedCSIS 2025 organizers
- Stockfish developers
- Maia Chess Project
- KnowledgePit.ai
