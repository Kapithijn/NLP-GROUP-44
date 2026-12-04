import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PART3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART3_DIR))

from utils.generate import Generation, parse_generated_string


INSTRUCTION = """Decide whether the two sentences below express the same meaning.
(A) Not a paraphrase: the sentences have different meanings.
(B) Paraphrase: the sentences have the same meaning.
Reply with only A or B."""
MODEL_NAME = "qwen3-0.6b-ft-lora"
DEFAULT_ADAPTER = (
    PART3_DIR / "lora-models" / "qwen3-0.6b-fold-0" / "lora-adapter"
)


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def format_pair(sentence1: str, sentence2: str) -> str:
    return f"Sentence 1: {sentence1}\nSentence 2: {sentence2}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the existing PAWS-finetuned Qwen3 adapter on MRPC."
    )
    parser.add_argument("--device", default=None, help="Defaults to CUDA, MPS, or CPU.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of validation examples (defaults to all examples).",
    )
    parser.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument(
        "--output-dir", type=Path, default=PART3_DIR / "predictions" / "ood_mrpc"
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not (args.adapter_path / "adapter_config.json").is_file():
        parser.error(
            f"Fine-tuned adapter not found at {args.adapter_path}. "
            "Pass its directory with --adapter-path."
        )

    dataset = load_dataset("nyu-mll/glue", "mrpc", split="validation")
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    examples = [
        (
            format_pair(item["sentence1"], item["sentence2"]),
            int(item["label"]),
        )
        for item in dataset
    ]
    if not examples:
        raise ValueError("The MRPC validation split contains no examples.")
    if any(label not in (0, 1) for _, label in examples):
        raise ValueError("MRPC labels must be 0 (not paraphrase) or 1 (paraphrase).")

    device = args.device or choose_device()
    print(
        f"Evaluating {len(examples)} MRPC validation examples with "
        f"{MODEL_NAME} on {device}"
    )
    generator = Generation(
        MODEL_NAME,
        device=device,
        max_new_tokens=32,
        adapter_path=str(args.adapter_path),
    )

    predictions = []
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start : start + args.batch_size]
        questions = [question for question, _ in batch]
        _, generated_strings = generator.generate_greedy_batch(
            questions, INSTRUCTION
        )
        batch_predictions = [
            parse_generated_string(output) for output in generated_strings
        ]

        for attempt in range(3):
            failed = [
                i for i, prediction in enumerate(batch_predictions) if prediction == -1
            ]
            if not failed:
                break
            _, retries = generator.generate_samples_batch(
                [questions[i] for i in failed],
                INSTRUCTION,
                seed=attempt,
            )
            for i, output in zip(failed, retries):
                generated_strings[i] = output
                batch_predictions[i] = parse_generated_string(output)

        for (question, label), output, prediction in zip(
            batch, generated_strings, batch_predictions
        ):
            predictions.append(
                {
                    "sentence_pair": question,
                    "label": label,
                    "generated_string": output,
                    "predicted_label": prediction,
                }
            )
        print(f"Processed {min(start + args.batch_size, len(examples))}/{len(examples)}")

    gold = [item["label"] for item in predictions]
    predicted = [item["predicted_label"] for item in predictions]
    metrics = {
        "accuracy": accuracy_score(gold, predicted),
        "macro_precision": precision_score(gold, predicted, average="macro", zero_division=0),
        "macro_recall": recall_score(gold, predicted, average="macro", zero_division=0),
        "macro_f1": f1_score(gold, predicted, average="macro", zero_division=0),
    }

    result = {
        "dataset": "nyu-mll/glue:mrpc",
        "split": "validation",
        "num_examples": len(predictions),
        "model": MODEL_NAME,
        "adapter_path": str(args.adapter_path),
        "device": device,
        "label_mapping": {"0": "not paraphrase", "1": "paraphrase"},
        "metrics": metrics,
        "predictions": predictions,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "qwen3-0.6b-ft-lora_mrpc.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("MRPC OOD metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Saved predictions and metrics to {result_path}")


if __name__ == "__main__":
    main()
