"""
Data Preparation Script for Gemma 4 Text-to-SQL Fine-Tuning.

Loads, inspects, cleans, reformats, and splits the b-mc2/sql-create-context dataset
into Gemma 4 chat template format for Unsloth/Gemma fine-tuning.
"""

import argparse
import json
import os
import random
from typing import Any, Dict, List, Tuple
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from transformers import AutoTokenizer


def load_raw_dataset() -> Dataset:
    """
    Load the b-mc2/sql-create-context dataset from Hugging Face.

    Returns:
        Dataset: Raw Hugging Face dataset.
    """
    print("[STEP 1] Loading dataset 'b-mc2/sql-create-context'...")
    dataset = load_dataset("b-mc2/sql-create-context")
    if isinstance(dataset, dict) or hasattr(dataset, "keys"):
        split_names = list(dataset.keys())
        print(f"Dataset loaded splits: {split_names}")
        raw_ds = dataset[split_names[0]]
    else:
        raw_ds = dataset
    return raw_ds


def print_initial_stats(records: List[Dict[str, Any]]) -> None:
    """
    Print basic statistics of the raw dataset before cleaning.

    Args:
        records (List[Dict[str, Any]]): List of raw record dicts.
    """
    total_count = len(records)
    print(f"\n--- Initial Dataset Inspection ---")
    print(f"Total raw rows: {total_count}")

    for field in ["question", "context", "answer"]:
        lengths = [len(str(r.get(field, ""))) for r in records]
        avg_len = sum(lengths) / total_count if total_count > 0 else 0
        min_len = min(lengths) if total_count > 0 else 0
        max_len = max(lengths) if total_count > 0 else 0
        print(
            f"Field '{field}': Avg length = {avg_len:.1f} chars | "
            f"Min = {min_len} chars | Max = {max_len} chars"
        )


def load_and_clean(
    records: List[Dict[str, Any]],
    max_context_length: int = 2000,
    max_duplicate_questions: int = 3,
) -> List[Dict[str, Any]]:
    """
    Clean and filter the dataset step by step, logging row drops per step.

    Args:
        records (List[Dict[str, Any]]): Raw record list.
        max_context_length (int): Max allowed character length for context.
        max_duplicate_questions (int): Max allowed occurrences of near-duplicate questions.

    Returns:
        List[Dict[str, Any]]: Cleaned and filtered record list.
    """
    print("\n--- Cleaning & Filtering Dataset ---")
    current_records = records
    initial_total = len(current_records)

    # 1. Null / Empty filter
    step1_filtered = []
    for r in current_records:
        q = str(r.get("question", "") or "").strip()
        c = str(r.get("context", "") or "").strip()
        a = str(r.get("answer", "") or "").strip()
        if q and c and a:
            step1_filtered.append(r)
    dropped1 = len(current_records) - len(step1_filtered)
    print(f"Filter 1: Empty/Null values -> Dropped {dropped1} rows (Remaining: {len(step1_filtered)})")
    current_records = step1_filtered

    # 2. Schema check (CREATE TABLE)
    step2_filtered = []
    for r in current_records:
        if "CREATE TABLE" in str(r.get("context", "")).upper():
            step2_filtered.append(r)
    dropped2 = len(current_records) - len(step2_filtered)
    print(f"Filter 2: Missing 'CREATE TABLE' -> Dropped {dropped2} rows (Remaining: {len(step2_filtered)})")
    current_records = step2_filtered

    # 3. SQL Keyword check in answer
    valid_keywords = ("SELECT", "INSERT", "UPDATE", "DELETE")
    step3_filtered = []
    for r in current_records:
        answer_str = str(r.get("answer", "")).strip()
        first_word = answer_str.split()[0].upper() if answer_str else ""
        if first_word.startswith(valid_keywords):
            step3_filtered.append(r)
    dropped3 = len(current_records) - len(step3_filtered)
    print(f"Filter 3: Answer non-SQL keyword -> Dropped {dropped3} rows (Remaining: {len(step3_filtered)})")
    current_records = step3_filtered

    # 4. Context length check
    step4_filtered = []
    for r in current_records:
        if len(str(r.get("context", ""))) <= max_context_length:
            step4_filtered.append(r)
    dropped4 = len(current_records) - len(step4_filtered)
    print(
        f"Filter 4: Context length > {max_context_length} chars -> "
        f"Dropped {dropped4} rows (Remaining: {len(step4_filtered)})"
    )
    current_records = step4_filtered

    # 5. Exact duplicate check (question + context + answer)
    step5_filtered = []
    seen_exact = set()
    for r in current_records:
        tup = (str(r["question"]).strip(), str(r["context"]).strip(), str(r["answer"]).strip())
        if tup not in seen_exact:
            seen_exact.add(tup)
            step5_filtered.append(r)
    dropped5 = len(current_records) - len(step5_filtered)
    print(f"Filter 5: Exact duplicates -> Dropped {dropped5} rows (Remaining: {len(step5_filtered)})")
    current_records = step5_filtered

    # 6. Near-duplicate questions filter (case-insensitive & whitespace-normalized)
    step6_filtered = []
    question_counts: Dict[str, int] = {}
    for r in current_records:
        norm_q = " ".join(str(r["question"]).lower().split())
        count = question_counts.get(norm_q, 0)
        if count < max_duplicate_questions:
            question_counts[norm_q] = count + 1
            step6_filtered.append(r)
    dropped6 = len(current_records) - len(step6_filtered)
    print(
        f"Filter 6: Near-duplicate questions (> {max_duplicate_questions} occurrences) -> "
        f"Dropped {dropped6} rows (Remaining: {len(step6_filtered)})"
    )
    current_records = step6_filtered

    total_dropped = initial_total - len(current_records)
    print(f"Total rows dropped across all filters: {total_dropped} (From {initial_total} to {len(current_records)})")
    return current_records


def apply_template(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Format each cleaned record into Gemma 4 chat template using Hugging Face tokenizer or manual fallback.

    Args:
        records (List[Dict[str, Any]]): Cleaned record list.

    Returns:
        List[Dict[str, Any]]: Processed records with 'formatted_text' added.
    """
    print("\n--- Applying Gemma 4 Chat Template ---")
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")

    model_id = "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit"
    tokenizer = None
    path_used = ""

    print(f"[INFO] Attempting to load tokenizer '{model_id}'...")
    print("[INFO] Note: Only downloading lightweight tokenizer config & files (no full model weights).")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        path_used = f"AutoTokenizer ('{model_id}')"
        print(f"[INFO] Tokenizer successfully loaded via {path_used}.")
    except Exception as e:
        path_used = "Manual Fallback"
        print(f"[WARNING] Tokenizer load failed ({e}). Falling back to manual Gemma template construction.")

    formatted_records = []
    for r in records:
        q = str(r["question"]).strip()
        c = str(r["context"]).strip()
        a = str(r["answer"]).strip()

        user_content = f"Given the following database schema:\n\n{c}\n\nWrite a SQL query to answer this question: {q}"

        formatted_text = ""
        if tokenizer is not None:
            try:
                messages = [
                    {"role": "user", "content": user_content},
                    {"role": "model", "content": a},
                ]
                formatted_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, enable_thinking=False
                )
            except Exception as e:
                # If apply_chat_template fails with specific kwargs, retry without enable_thinking
                try:
                    formatted_text = tokenizer.apply_chat_template(messages, tokenize=False)
                except Exception:
                    formatted_text = (
                        f"<bos><start_of_turn>user\n{user_content}<end_of_turn>\n"
                        f"<start_of_turn>model\n{a}<end_of_turn>"
                    )
        else:
            formatted_text = (
                f"<bos><start_of_turn>user\n{user_content}<end_of_turn>\n"
                f"<start_of_turn>model\n{a}<end_of_turn>"
            )

        formatted_records.append(
            {
                "question": q,
                "context": c,
                "answer": a,
                "formatted_text": formatted_text,
            }
        )

    print(f"[INFO] Formatted {len(formatted_records)} records using path: {path_used}")
    return formatted_records


def split_dataset(
    records: List[Dict[str, Any]],
    output_dir: str = "data/",
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Shuffle dataset, split 85% train, 7.5% val, 7.5% test, assert zero overlap, and write JSONL files.

    Args:
        records (List[Dict[str, Any]]): Formatted dataset records.
        output_dir (str): Output directory for split files.
        seed (int): Random seed for reproducible shuffling.

    Returns:
        Tuple[List, List, List]: (train_records, val_records, test_records)
    """
    print("\n--- Splitting Dataset (85% Train / 7.5% Val / 7.5% Test) ---")
    random.seed(seed)
    shuffled = list(records)
    random.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * 0.85)
    n_val = int(n_total * 0.075)
    n_test = n_total - n_train - n_val

    train_records = shuffled[:n_train]
    val_records = shuffled[n_train : n_train + n_val]
    test_records = shuffled[n_train + n_val :]

    # Assert zero overlap between splits
    train_keys = {(r["question"], r["context"]) for r in train_records}
    val_keys = {(r["question"], r["context"]) for r in val_records}
    test_keys = {(r["question"], r["context"]) for r in test_records}

    assert len(train_keys & val_keys) == 0, "Overlap detected between Train and Val splits!"
    assert len(train_keys & test_keys) == 0, "Overlap detected between Train and Test splits!"
    assert len(val_keys & test_keys) == 0, "Overlap detected between Val and Test splits!"
    print("[ASSERT OK] Confirmed zero overlap across Train, Val, and Test splits.")

    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "train": os.path.join(output_dir, "train.jsonl"),
        "val": os.path.join(output_dir, "val.jsonl"),
        "test": os.path.join(output_dir, "test.jsonl"),
    }

    for name, path in paths.items():
        data_subset = (
            train_records if name == "train" else (val_records if name == "val" else test_records)
        )
        with open(path, "w", encoding="utf-8") as f:
            for item in data_subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved {len(data_subset)} rows to '{path}'")

    return train_records, val_records, test_records


def print_summary(
    raw_count: int,
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    seed: int = 42,
) -> None:
    """
    Print final summary stats, schema distribution, and 3 random sample formatted outputs.

    Args:
        raw_count (int): Total raw input rows.
        train_records (List[Dict[str, Any]]): Train split records.
        val_records (List[Dict[str, Any]]): Val split records.
        test_records (List[Dict[str, Any]]): Test split records.
        seed (int): Seed for sample selection.
    """
    all_cleaned = train_records + val_records + test_records
    cleaned_count = len(all_cleaned)

    print("\n================ FINAL SUMMARY REPORT ================")
    print(f"Raw Input Rows:    {raw_count}")
    print(f"Cleaned Total:     {cleaned_count} ({cleaned_count / raw_count * 100:.2f}% retained)")
    print(f"  |-- Train Split: {len(train_records)} (85.0%)")
    print(f"  |-- Val Split:   {len(val_records)} (7.5%)")
    print(f"  \\-- Test Split:  {len(test_records)} (7.5%)")

    # Distribution check: single vs multi table schemas
    single_table_count = sum(1 for r in all_cleaned if r["context"].upper().count("CREATE TABLE") == 1)
    multi_table_count = sum(1 for r in all_cleaned if r["context"].upper().count("CREATE TABLE") > 1)

    print(f"\n--- Schema Distribution Check ---")
    print(f"Single-table schemas: {single_table_count} ({single_table_count / cleaned_count * 100:.1f}%)")
    print(f"Multi-table schemas:  {multi_table_count} ({multi_table_count / cleaned_count * 100:.1f}%)")

    print("\n--- 3 Random Formatted Chat Template Examples ---")
    random.seed(seed)
    samples = random.sample(all_cleaned, k=min(3, cleaned_count))
    for i, sample in enumerate(samples, 1):
        print(f"\n=== Sample {i} ===")
        print(sample["formatted_text"])
    print("======================================================")


def main() -> None:
    """
    Main orchestration function for prepare_data.py.
    """
    parser = argparse.ArgumentParser(
        description="Prepare and clean b-mc2/sql-create-context dataset for Gemma 4 fine-tuning."
    )
    parser.add_argument(
        "--max-context-length",
        type=int,
        default=2000,
        help="Maximum allowed character length for context schema (default: 2000)",
    )
    parser.add_argument(
        "--max-duplicate-questions",
        type=int,
        default=3,
        help="Maximum allowed occurrences for near-duplicate questions (default: 3)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/",
        help="Output directory for train/val/test jsonl files (default: data/)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset shuffling and sampling (default: 42)",
    )

    args = parser.parse_args()

    # Step 1: Load raw dataset & inspect
    raw_ds = load_raw_dataset()
    raw_records = [dict(row) for row in raw_ds]
    raw_count = len(raw_records)
    print_initial_stats(raw_records)

    # Step 2: Clean & filter dataset
    cleaned_records = load_and_clean(
        raw_records,
        max_context_length=args.max_context_length,
        max_duplicate_questions=args.max_duplicate_questions,
    )

    # Step 3: Reformat into Gemma chat template
    formatted_records = apply_template(cleaned_records)

    # Step 4 & 5: Train / Val / Test Split & save JSONL
    train_recs, val_recs, test_recs = split_dataset(
        formatted_records,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    # Step 6: Print final summary & sample outputs
    print_summary(
        raw_count=raw_count,
        train_records=train_recs,
        val_records=val_recs,
        test_records=test_recs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
