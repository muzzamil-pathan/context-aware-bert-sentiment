"""
Context-based aspect-level sentiment analysis with an improved BERT model.

Companion code for:
  Pathan, Karim, Junejo & Salam (2026), "Context-Based Aspect Level
  Sentiment Analysis for Cross Domain Using Improved BERT",
  Spectrum of Engineering Sciences, 4(2), 1451-1471.
  https://thesesjournal.com/index.php/1/article/view/3215

Input format (CSV): sentence, aspect, label
  label in {positive, neutral, negative}

The context-aware input pairs the sentence with its aspect term:
    [CLS] sentence [SEP] aspect [SEP]
so the encoder's attention is guided to the context around the aspect,
following the approach described in the paper.

Usage:
    python aspect_sentiment_bert.py --train train.csv --test test.csv
"""

import argparse

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    get_linear_schedule_with_warmup,
)

LABELS = {"negative": 0, "neutral": 1, "positive": 2}
MODEL_NAME = "bert-base-uncased"


class AspectSentimentDataset(Dataset):
    """Sentence-aspect pairs tokenized for BERT."""

    def __init__(self, frame: pd.DataFrame, tokenizer: BertTokenizer, max_len: int = 128):
        self.examples = []
        for _, row in frame.iterrows():
            encoded = tokenizer(
                str(row["sentence"]),
                str(row["aspect"]),
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt",
            )
            self.examples.append(
                {
                    "input_ids": encoded["input_ids"].squeeze(0),
                    "attention_mask": encoded["attention_mask"].squeeze(0),
                    "label": LABELS[str(row["label"]).strip().lower()],
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


def train_one_epoch(model, loader, optimizer, scheduler, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["label"].to(device),
        )
        outputs.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += outputs.loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device) -> None:
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        y_pred.extend(torch.argmax(logits, dim=1).cpu().tolist())
        y_true.extend(batch["label"].tolist())
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(classification_report(y_true, y_pred,
                                target_names=["negative", "neutral", "positive"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Training CSV")
    parser.add_argument("--test", required=True, help="Test CSV")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS)
    ).to(device)

    train_loader = DataLoader(
        AspectSentimentDataset(pd.read_csv(args.train), tokenizer),
        batch_size=args.batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        AspectSentimentDataset(pd.read_csv(args.test), tokenizer),
        batch_size=args.batch_size,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0,
        num_training_steps=len(train_loader) * args.epochs,
    )

    for epoch in range(args.epochs):
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        print(f"Epoch {epoch + 1}/{args.epochs} — loss {loss:.4f}")

    evaluate(model, test_loader, device)


if __name__ == "__main__":
    main()
