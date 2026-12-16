# Context-Based Aspect-Level Sentiment Analysis Using Improved BERT

Companion code for the paper:

> **Pathan, M.**, Karim, S., Junejo, M. A., & Salam, A. (2026). *Context-Based Aspect Level Sentiment Analysis for Cross Domain Using Improved BERT.* Spectrum of Engineering Sciences, 4(2), 1451–1471.
> 📄 [Read the paper](https://thesesjournal.com/index.php/1/article/view/3215)

## Overview

Aspect-level sentiment analysis (ABSA) goes beyond document sentiment: given a sentence and a specific **aspect** within it, the model predicts the sentiment expressed *toward that aspect* — the same sentence can praise a laptop's screen while criticizing its battery.

This project implements the paper's approach:

1. **Context-aware input construction** — the aspect term is explicitly marked and paired with the sentence, so the encoder attends to the context that surrounds the aspect.
2. **Improved BERT classifier** — a fine-tuned BERT encoder with a classification head over the pooled representation, trained for three-way sentiment (positive / neutral / negative).
3. **Cross-domain evaluation** — the training and evaluation split is organized so the model can be tested on a domain different from the one it was trained on, as studied in the paper.

## Usage

Prepare a CSV with columns `sentence`, `aspect`, `label` (label in {positive, neutral, negative}):

```bash
pip install -r requirements.txt
python aspect_sentiment_bert.py --train train.csv --test test.csv --epochs 3
```

The script fine-tunes the model, evaluates it on the test set, and prints accuracy and the per-class classification report.

## Author

**Muzzamil Pathan** — PhD Candidate in Software Development, University of Fairfax
🌐 [muzzamilpathan.com](https://muzzamilpathan.com) · [Google Scholar](https://scholar.google.com/citations?hl=en&user=ctSanOMAAAAJ) · [ORCID](https://orcid.org/0009-0002-2578-6188)
