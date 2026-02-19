import argparse
import pandas as pd
import numpy as np
import torch
import time

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score
from .topsis import calculate_topsis


def evaluate_model(model_name, texts, labels, device):
    print(f"\nEvaluating {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    predictions = []
    start_time = time.time()

    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=1).item()
            predictions.append(pred)

    end_time = time.time()

    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions)
    inference_time = (end_time - start_time) * 1000  # ms

    model_size = sum(p.numel() for p in model.parameters()) * 4 / (1024 ** 2)

    return acc, f1, inference_time, model_size


def main():
    parser = argparse.ArgumentParser(
        description="Compare HuggingFace models using TOPSIS"
    )

    parser.add_argument(
        "--models",
        required=True,
        help="Comma separated HuggingFace model names"
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="CSV file with text,label columns"
    )

    parser.add_argument(
        "--output",
        default="results.csv",
        help="Output CSV filename"
    )

    args = parser.parse_args()

    models = args.models.split(',')

    df = pd.read_csv(args.dataset)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns")

    texts = df["text"].tolist()
    labels = df["label"].tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    results = []

    for model_name in models:
        acc, f1, time_ms, size_mb = evaluate_model(
            model_name, texts, labels, device
        )
        results.append([model_name, acc, f1, time_ms, size_mb])

    result_df = pd.DataFrame(results, columns=[
        "Model", "Accuracy", "F1_Score", "Time_ms", "Size_MB"
    ])

    weights = [0.35, 0.35, 0.15, 0.15]
    impacts = ['+', '+', '-', '-']

    matrix = result_df[["Accuracy", "F1_Score", "Time_ms", "Size_MB"]].values

    result_df["TOPSIS_Score"] = calculate_topsis(matrix, weights, impacts)
    result_df["Rank"] = result_df["TOPSIS_Score"].rank(ascending=False).astype(int)

    result_df = result_df.sort_values("Rank")

    result_df.to_csv(args.output, index=False)

    print("\nFinal Ranking:\n")
    print(result_df)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
