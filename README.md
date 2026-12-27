# machine-unlearning-cifar10
Machine unlearning on CIFAR-10: comparing retraining, fine-tuning and gradient ascent, evaluated with forget/retain accuracy, confidence analysis and membership inference attacks.

# Machine Unlearning on CIFAR-10

> 🚧 Work in progress – results will be added as experiments complete.

## Motivation
Privacy regulations such as the GDPR ("right to be forgotten") require that
personal data can be removed on request – including its influence on trained
models. Retraining from scratch is the exact solution but is expensive.
**Machine unlearning** aims to remove the influence of specific training data
more cheaply.

This project compares simple unlearning methods against the retraining gold
standard and asks: *does the model really forget, or does it only appear to?*

## Setup
- **Dataset:** CIFAR-10 (50k train / 10k test, 10 classes)
- **Model:** ResNet-18 adapted for 32×32 images
- **Forget scenarios:**
  1. Class forgetting – remove one full class (e.g. "airplane")
  2. Random forgetting – remove a random 10 % of the training data

## Methods
| Method | Idea |
|---|---|
| **Retrain** (gold standard) | Train from scratch on the retain set only |
| **Fine-tuning** | Continue training the original model on the retain set only |
| **Gradient ascent** | Maximize the loss on the forget set |

## Evaluation
- **Accuracy** on forget set, retain set and test set
- **Confidence distributions** on forget vs. test data
  (a model that "forgot" should be as uncertain on the forget set as on unseen data)
- **Membership inference attack (MIA):** can an attacker tell whether a
  sample was in the training set? Success close to 50 % = good forgetting
- **Runtime** compared to retraining

## Results
*Coming soon.*


## Project structure
```
src/
├── data.py       # data loading, forget/retain split
├── model.py      # ResNet-18 for CIFAR-10
├── train.py      # original model + retrain baseline
├── unlearn.py    # unlearning methods
└── evaluate.py   # metrics, plots, MIA
results/          # figures and metrics
```

## How to run
```bash
pip install -r requirements.txt
python src/train.py
python src/unlearn.py
python src/evaluate.py
```

## References
- Bourtoule et al., *Machine Unlearning*, IEEE S&P 2021
- Golatkar et al., *Eternal Sunshine of the Spotless Net*, CVPR 2020
- Kurmanji et al., *Towards Unbounded Machine Unlearning*, NeurIPS 2023
- Shokri et al., *Membership Inference Attacks Against Machine Learning Models*, IEEE S&P 2017
