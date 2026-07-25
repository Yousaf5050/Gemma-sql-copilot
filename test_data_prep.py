"""
Verification Test Suite for the Prepared Dataset (data/train.jsonl, data/val.jsonl, data/test.jsonl).
"""

import json
import math
import os
import random
import sys
from collections import Counter
from typing import Any, Dict, List, Set, Tuple


SPLIT_FILES = {
    "train": "data/train.jsonl",
    "val": "data/val.jsonl",
    "test": "data/test.jsonl",
}


def load_file_records(file_path: str) -> Tuple[List[Dict[str, Any]], List[Tuple[int, str]]]:
    """
    Load JSONL file line by line.

    Returns:
        Tuple[List[Dict[str, Any]], List[Tuple[int, str]]]:
            (parsed_records, parse_errors) where parse_errors contains (line_number, error_message).
    """
    records = []
    errors = []
    if not os.path.exists(file_path):
        errors.append((0, f"File does not exist: {file_path}"))
        return records, errors

    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            try:
                data = json.loads(line_str)
                records.append(data)
            except Exception as e:
                errors.append((idx, str(e)))

    return records, errors


def compute_stats(numbers: List[int]) -> Dict[str, float]:
    """Compute min, max, mean, and median for a list of integers."""
    if not numbers:
        return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    sorted_nums = sorted(numbers)
    n = len(sorted_nums)
    min_val = sorted_nums[0]
    max_val = sorted_nums[-1]
    mean_val = sum(sorted_nums) / n
    if n % 2 == 1:
        median_val = float(sorted_nums[n // 2])
    else:
        median_val = (sorted_nums[n // 2 - 1] + sorted_nums[n // 2]) / 2.0
    return {"min": min_val, "max": max_val, "mean": mean_val, "median": median_val}


def main():
    print("==========================================================================")
    print("          VERIFICATION TEST SUITE: GEMMA SQL COPILOT DATASET              ")
    print("==========================================================================")

    # Pre-load data from all 3 files
    raw_data: Dict[str, List[Dict[str, Any]]] = {}
    load_errors: Dict[str, List[Tuple[int, str]]] = {}

    for name, path in SPLIT_FILES.items():
        recs, errs = load_file_records(path)
        raw_data[name] = recs
        load_errors[name] = errs

    results: Dict[int, Tuple[bool, str]] = {}

    # --------------------------------------------------------------------------
    # Part A: File-level structural integrity
    # --------------------------------------------------------------------------

    # Check 1: Valid JSON per line
    print("\n--- Check 1: Valid JSON per line ---")
    c1_passed = True
    c1_msg = ""
    c1_failures = []
    for name, errs in load_errors.items():
        if errs:
            c1_passed = False
            for line_num, err in errs[:5]:
                c1_failures.append(f"{name}.jsonl line {line_num}: {err}")
    if c1_passed:
        print("[PASSED] All lines across train, val, and test JSONL files parsed valid JSON.")
        c1_msg = "All lines across all files contain valid JSON."
    else:
        print(f"[FAILED] Found {len(c1_failures)} JSON syntax errors across files.")
        for msg in c1_failures:
            print(f"  - {msg}")
        c1_msg = f"Found JSON syntax errors: {c1_failures[0]}"
    results[1] = (c1_passed, c1_msg)

    # Check 2: Required fields present
    print("\n--- Check 2: Required fields present ---")
    c2_passed = True
    c2_msg = ""
    expected_keys = {"question", "context", "answer", "formatted_text"}
    c2_missing_errs = []
    c2_extra_warns = []

    for name, recs in raw_data.items():
        for idx, r in enumerate(recs, start=1):
            keys = set(r.keys())
            missing = expected_keys - keys
            if missing:
                c2_missing_errs.append(f"{name}.jsonl line {idx}: Missing keys {missing}")
            extra = keys - expected_keys
            if extra and len(c2_extra_warns) < 5:
                c2_extra_warns.append(f"{name}.jsonl line {idx}: Extra keys {extra}")

    if c2_extra_warns:
        print(f"  [WARNING] Unexpected extra keys found (showing first {len(c2_extra_warns)}):")
        for w in c2_extra_warns:
            print(f"    - {w}")

    if not c2_missing_errs:
        print(f"[PASSED] All records in all splits contain exact required keys: {expected_keys}")
        c2_msg = "Required keys present in all records."
    else:
        c2_passed = False
        print(f"[FAILED] Found {len(c2_missing_errs)} records missing required keys:")
        for err in c2_missing_errs[:5]:
            print(f"  - {err}")
        c2_msg = c2_missing_errs[0]
    results[2] = (c2_passed, c2_msg)

    # Check 3: No empty required fields
    print("\n--- Check 3: No empty required fields ---")
    c3_passed = True
    c3_msg = ""
    c3_failures = []

    for name, recs in raw_data.items():
        for idx, r in enumerate(recs, start=1):
            for k in expected_keys:
                val = str(r.get(k, "") or "").strip()
                if not val:
                    c3_failures.append(f"{name}.jsonl line {idx}: Empty or whitespace-only field '{k}'")

    if not c3_failures:
        print("[PASSED] All required fields in all splits are non-empty strings.")
        c3_msg = "No empty required fields found."
    else:
        c3_passed = False
        print(f"[FAILED] Found {len(c3_failures)} empty/whitespace required fields:")
        for err in c3_failures[:5]:
            print(f"  - {err}")
        c3_msg = c3_failures[0]
    results[3] = (c3_passed, c3_msg)

    # Check 4: Row counts match expectations
    print("\n--- Check 4: Row counts & split proportions ---")
    counts = {name: len(recs) for name, recs in raw_data.items()}
    total_rows = sum(counts.values())
    c4_passed = True
    c4_msg = ""

    if total_rows == 0:
        c4_passed = False
        c4_msg = "Total row count across all splits is 0."
        print(f"[FAILED] {c4_msg}")
    else:
        print(f"Total Combined Rows: {total_rows}")
        percentages = {name: (cnt / total_rows) * 100 for name, cnt in counts.items()}
        for name in ["train", "val", "test"]:
            print(f"  - {name}.jsonl: {counts[name]} rows ({percentages[name]:.2f}%)")

        # Expect roughly ~85% train, ~7.5% val, ~7.5% test
        train_p, val_p, test_p = percentages["train"], percentages["val"], percentages["test"]
        if 80.0 <= train_p <= 90.0 and 5.0 <= val_p <= 10.0 and 5.0 <= test_p <= 10.0:
            print("[PASSED] Row counts and split percentages match expected 85% / 7.5% / 7.5% proportions.")
            c4_msg = f"Split proportions OK: Train {train_p:.1f}%, Val {val_p:.1f}%, Test {test_p:.1f}%"
        else:
            c4_passed = False
            c4_msg = f"Proportions out of expected range: Train {train_p:.1f}%, Val {val_p:.1f}%, Test {test_p:.1f}%"
            print(f"[FAILED] {c4_msg}")
    results[4] = (c4_passed, c4_msg)

    # --------------------------------------------------------------------------
    # Part B: Cross-split leakage checks
    # --------------------------------------------------------------------------

    # Check 5: No duplicate (question, context) pairs within a single file
    print("\n--- Check 5: Intra-file duplicate (question, context) pairs ---")
    c5_passed = True
    c5_msg = ""
    c5_failures = []

    for name, recs in raw_data.items():
        seen = set()
        for idx, r in enumerate(recs, start=1):
            pair = (str(r["question"]).strip(), str(r["context"]).strip())
            if pair in seen:
                c5_failures.append(f"{name}.jsonl line {idx}: Duplicate pair (Q: '{pair[0][:40]}...')")
            else:
                seen.add(pair)

    if not c5_failures:
        print("[PASSED] No duplicate (question, context) pairs found within any single split file.")
        c5_msg = "No intra-file duplicates found."
    else:
        c5_passed = False
        print(f"[FAILED] Found {len(c5_failures)} duplicate pairs within single files:")
        for err in c5_failures[:5]:
            print(f"  - {err}")
        c5_msg = c5_failures[0]
    results[5] = (c5_passed, c5_msg)

    # Check 6: No (question, context) pair appears in more than one of the three files
    print("\n--- Check 6: Cross-split leakage (inter-file overlap) ---")
    c6_passed = True
    c6_msg = ""

    split_sets: Dict[str, Set[Tuple[str, str]]] = {
        name: {(str(r["question"]).strip(), str(r["context"]).strip()) for r in recs}
        for name, recs in raw_data.items()
    }

    overlaps = {
        "train_val": split_sets["train"] & split_sets["val"],
        "train_test": split_sets["train"] & split_sets["test"],
        "val_test": split_sets["val"] & split_sets["test"],
    }

    total_leakage = sum(len(s) for s in overlaps.values())
    if total_leakage == 0:
        print("[PASSED] Zero cross-split leakage! (train intersect val = 0, train intersect test = 0, val intersect test = 0)")
        c6_msg = "Zero cross-split leakage detected."
    else:
        c6_passed = False
        print(f"[FAILED] Detected cross-split leakage! Total overlapping pairs: {total_leakage}")
        for pair_name, leaked in overlaps.items():
            print(f"  - Intersect {pair_name}: {len(leaked)} overlapping pairs")
            if leaked:
                print("    Sample overlapping pairs (up to 5):")
                for q, c in list(leaked)[:5]:
                    print(f"      * Q: '{q[:50]}...' | Schema: '{c[:40]}...'")
        c6_msg = f"Detected {total_leakage} overlapping (question, context) pairs across splits."
    results[6] = (c6_passed, c6_msg)

    # Check 7: Near-duplicate question frequency across combined dataset
    print("\n--- Check 7: Question near-duplicate frequency across combined dataset ---")
    c7_passed = True
    c7_msg = ""
    q_counter = Counter()

    for name, recs in raw_data.items():
        for r in recs:
            norm_q = " ".join(str(r["question"]).lower().split())
            q_counter[norm_q] += 1

    over_limit = {q: count for q, count in q_counter.items() if count > 3}

    if not over_limit:
        print("[PASSED] All question strings appear <= 3 times across the entire combined dataset.")
        c7_msg = "No near-duplicate question appeared > 3 times across combined dataset."
    else:
        c7_passed = False
        print(f"[FAILED] Found {len(over_limit)} question strings appearing > 3 times across combined dataset:")
        for q, cnt in list(over_limit.items())[:5]:
            print(f"  - Count={cnt} | Q: '{q}'")
        c7_msg = f"Found {len(over_limit)} questions appearing > 3 times across combined dataset."
    results[7] = (c7_passed, c7_msg)

    # --------------------------------------------------------------------------
    # Part C: Gemma chat template correctness
    # --------------------------------------------------------------------------

    # Check 8: Template tokens present
    print("\n--- Check 8: Template tokens present ---")
    c8_passed = True
    c8_msg = ""
    c8_failures = []

    for name, recs in raw_data.items():
        for idx, r in enumerate(recs, start=1):
            text = str(r.get("formatted_text", ""))
            # Support both standard Gemma tags (<start_of_turn>/<end_of_turn>)
            # and Unsloth / Gemma 4 tokenizer tags (<|turn>/<turn|>)
            has_standard = text.count("<start_of_turn>") >= 2 and text.count("<end_of_turn>") >= 2
            has_unsloth = text.count("<|turn>") >= 2 and text.count("<turn|>") >= 2

            if not (has_standard or has_unsloth):
                c8_failures.append(
                    f"{name}.jsonl line {idx}: Missing turn tokens in formatted_text "
                    f"(start_tags={text.count('<start_of_turn>')}, end_tags={text.count('<end_of_turn>')}, "
                    f"unsloth_start={text.count('<|turn>')}, unsloth_end={text.count('<turn|>')})"
                )

    if not c8_failures:
        print("[PASSED] All formatted_text entries contain required Gemma user & model turn tokens.")
        c8_msg = "Turn tokens present in all records."
    else:
        c8_passed = False
        print(f"[FAILED] Found {len(c8_failures)} records missing turn tokens:")
        for err in c8_failures[:5]:
            print(f"  - {err}")
        c8_msg = c8_failures[0]
    results[8] = (c8_passed, c8_msg)

    # Check 9: Template structure/ordering
    print("\n--- Check 9: Template structure/ordering & Answer placement ---")
    c9_passed = True
    c9_msg = ""
    c9_failures = []

    for name, recs in raw_data.items():
        for idx, r in enumerate(recs, start=1):
            text = str(r.get("formatted_text", ""))
            ans = str(r.get("answer", "")).strip()

            # Find user and model turn markers
            user_idx = text.find("<start_of_turn>user")
            if user_idx == -1:
                user_idx = text.find("<|turn>user")

            model_idx = text.find("<start_of_turn>model")
            if model_idx == -1:
                model_idx = text.find("<|turn>model")

            if user_idx == -1 or model_idx == -1:
                c9_failures.append(f"{name}.jsonl line {idx}: Could not find user/model turn markers")
                continue

            if user_idx >= model_idx:
                c9_failures.append(f"{name}.jsonl line {idx}: User marker does not precede model marker")
                continue

            # Check answer placement after model marker
            model_text = text[model_idx:]
            if ans not in model_text:
                c9_failures.append(f"{name}.jsonl line {idx}: Answer query missing from model turn")

    if not c9_failures:
        print("[PASSED] All records have correct turn order (user before model) and ground-truth answer in model turn.")
        c9_msg = "Template structure and answer placement verified."
    else:
        c9_passed = False
        print(f"[FAILED] Found {len(c9_failures)} template structure/answer placement errors:")
        for err in c9_failures[:5]:
            print(f"  - {err}")
        c9_msg = c9_failures[0]
    results[9] = (c9_passed, c9_msg)

    # Check 10: No raw template placeholder leakage
    print("\n--- Check 10: No raw template placeholder leakage ---")
    c10_passed = True
    c10_msg = ""
    c10_failures = []
    placeholders = ["{question}", "{context}", "{answer}", "{user_content}"]

    for name, recs in raw_data.items():
        for idx, r in enumerate(recs, start=1):
            text = str(r.get("formatted_text", ""))
            for ph in placeholders:
                if ph in text:
                    c10_failures.append(f"{name}.jsonl line {idx}: Raw placeholder '{ph}' leaked in formatted_text")

    if not c10_failures:
        print("[PASSED] Zero raw template placeholders ({question}, {context}, etc.) found in formatted_text.")
        c10_msg = "No placeholder leakage detected."
    else:
        c10_passed = False
        print(f"[FAILED] Found {len(c10_failures)} records with raw template placeholder leakage:")
        for err in c10_failures[:5]:
            print(f"  - {err}")
        c10_msg = c10_failures[0]
    results[10] = (c10_passed, c10_msg)

    # --------------------------------------------------------------------------
    # Part D: SQL/content sanity checks
    # --------------------------------------------------------------------------

    # Check 11: Answer starts with a valid SQL keyword
    print("\n--- Check 11: Answer starts with a valid SQL keyword ---")
    c11_passed = True
    c11_msg = ""
    c11_failures = []
    valid_keywords = ("SELECT", "INSERT", "UPDATE", "DELETE")

    for name, recs in raw_data.items():
        for idx, r in enumerate(recs, start=1):
            ans = str(r.get("answer", "")).strip()
            first_word = ans.split()[0].upper() if ans else ""
            if not first_word.startswith(valid_keywords):
                trunc_ans = ans[:100] + ("..." if len(ans) > 100 else "")
                c11_failures.append(f"{name}.jsonl line {idx}: Answer does not start with SQL keyword: '{trunc_ans}'")

    if not c11_failures:
        print("[PASSED] All answer fields start with a valid SQL keyword (SELECT, INSERT, UPDATE, DELETE).")
        c11_msg = "All answers start with valid SQL keywords."
    else:
        c11_passed = False
        print(f"[FAILED] Found {len(c11_failures)} answers not starting with valid SQL keywords:")
        for err in c11_failures[:5]:
            print(f"  - {err}")
        c11_msg = c11_failures[0]
    results[11] = (c11_passed, c11_msg)

    # Check 12: Context contains schema definition
    print("\n--- Check 12: Context contains schema definition (CREATE TABLE) ---")
    c12_passed = True
    c12_msg = ""
    c12_failures = []

    for name, recs in raw_data.items():
        for idx, r in enumerate(recs, start=1):
            ctx = str(r.get("context", ""))
            if "CREATE TABLE" not in ctx.upper():
                c12_failures.append(f"{name}.jsonl line {idx}: Context missing 'CREATE TABLE'")

    if not c12_failures:
        print("[PASSED] All context fields contain 'CREATE TABLE' schema definition.")
        c12_msg = "All context fields contain schema definitions."
    else:
        c12_passed = False
        print(f"[FAILED] Found {len(c12_failures)} records missing 'CREATE TABLE' in context:")
        for err in c12_failures[:5]:
            print(f"  - {err}")
        c12_msg = c12_failures[0]
    results[12] = (c12_passed, c12_msg)

    # Check 13: Length distribution sanity check
    print("\n--- Check 13: Length distribution sanity check ---")
    c13_passed = True
    c13_msg = ""
    c13_warnings = []

    for name, recs in raw_data.items():
        q_lens = [len(str(r.get("question", ""))) for r in recs]
        c_lens = [len(str(r.get("context", ""))) for r in recs]
        a_lens = [len(str(r.get("answer", ""))) for r in recs]

        q_stats = compute_stats(q_lens)
        c_stats = compute_stats(c_lens)
        a_stats = compute_stats(a_lens)

        print(f"File: {name}.jsonl ({len(recs)} records)")
        print(f"  - Question length: min={q_stats['min']}, max={q_stats['max']}, mean={q_stats['mean']:.1f}, median={q_stats['median']:.1f}")
        print(f"  - Context length:  min={c_stats['min']}, max={c_stats['max']}, mean={c_stats['mean']:.1f}, median={c_stats['median']:.1f}")
        print(f"  - Answer length:   min={a_stats['min']}, max={a_stats['max']}, mean={a_stats['mean']:.1f}, median={a_stats['median']:.1f}")

        # Check max context length warning (> 2000 chars)
        for idx, l in enumerate(c_lens, start=1):
            if l > 2000:
                c13_warnings.append(f"{name}.jsonl line {idx}: Context length {l} > 2000 chars")

    if c13_warnings:
        print(f"  [WARNING] Found {len(c13_warnings)} records exceeding max context length (2000 chars):")
        for w in c13_warnings[:5]:
            print(f"    - {w}")
    else:
        print("  [INFO] No records exceeded max context length (2000 chars).")

    print("[PASSED] Length distribution statistics computed and displayed successfully.")
    c13_msg = "Length distribution statistics verified."
    results[13] = (c13_passed, c13_msg)

    # --------------------------------------------------------------------------
    # Part E: Manual spot-check output
    # --------------------------------------------------------------------------

    # Check 14: Manual spot-check output
    print("\n--- Check 14: Manual spot-check output (5 random samples from train.jsonl) ---")
    train_recs = raw_data.get("train", [])
    c14_passed = True
    c14_msg = ""

    if not train_recs:
        c14_passed = False
        c14_msg = "train.jsonl is empty, cannot sample examples."
        print(f"[FAILED] {c14_msg}")
    else:
        random.seed(42)
        samples = random.sample(train_recs, k=min(5, len(train_recs)))
        for i, s in enumerate(samples, start=1):
            print(f"\n==================== Spot-Check Sample {i} ====================")
            print(s.get("formatted_text", ""))
        print("=================================================================")
        print("[PASSED] Printed 5 random formatted_text samples from train.jsonl for visual inspection.")
        c14_msg = "Visual spot-check samples printed successfully."
    results[14] = (c14_passed, c14_msg)

    # --------------------------------------------------------------------------
    # Final Summary Report
    # --------------------------------------------------------------------------
    print("\n==========================================================================")
    print("                     VERIFICATION TEST SUITE SUMMARY                      ")
    print("==========================================================================")

    total_checks = len(results)
    passed_count = sum(1 for p, _ in results.values() if p)
    failed_count = total_checks - passed_count

    print(f"Total Checks Executed: {total_checks}")
    print(f"Passed:                {passed_count}")
    print(f"Failed:                {failed_count}")
    print("--------------------------------------------------------------------------")

    failed_checks_list = []
    for check_num in sorted(results.keys()):
        passed, msg = results[check_num]
        status_str = "PASSED" if passed else "FAILED"
        print(f"Check {check_num:2d} [{status_str}]: {msg}")
        if not passed:
            failed_checks_list.append((check_num, msg))

    print("==========================================================================")

    if failed_count == 0:
        print("\nSUCCESS: All 14 verification checks PASSED cleanly! Data is ready for fine-tuning.")
        sys.exit(0)
    else:
        print(f"\nFAILURE: {failed_count} check(s) FAILED. Please review the details above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
