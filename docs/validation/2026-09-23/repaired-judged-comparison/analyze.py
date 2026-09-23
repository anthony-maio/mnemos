"""Reconstruct the final comparison from downloaded, unmodified Drive artifacts.

Run from the repository root with PYTHONPATH=. and the project Python environment.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.local_memory.harness import ExperimentConfig, compare_observation_metrics

METRICS = ("supported_precision", "no_answer_correct", "answerable_hits", "critical_retention")


def identity(row):
    return row["session_id"], row["repetition"]


def index(rows):
    result = {identity(row): row for row in rows}
    assert len(result) == len(rows), "Duplicate observation identity"
    return result


def fraction(rows, name):
    values = [value for row in rows for value in row[name]]
    assert all(isinstance(value, bool) for value in values)
    return {
        "numerator": sum(values),
        "denominator": len(values),
        "estimate": sum(values) / len(values) if values else None,
    }


def summarize(rows):
    complete = [row for row in rows if row["execution_status"] == "complete"]
    lifecycle = {
        op: dict(
            sum((Counter(row["raw_output"]["lifecycle_summary"][op]) for row in rows), Counter())
        )
        for op in ("correct", "forget")
    }
    calls = [
        call for row in rows for call in row["raw_output"]["provider_trace"].get("judge_calls", [])
    ]
    return {
        "observations": len(rows),
        "execution_status": dict(Counter(row["execution_status"] for row in rows)),
        "all_attempts": {name: fraction(rows, name) for name in METRICS},
        "complete": {name: fraction(complete, name) for name in METRICS},
        "lifecycle": lifecycle,
        "judge_usage": {
            "calls": len(calls),
            "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
            "estimated_cost_usd": sum(c.get("cost_usd", 0) for c in calls),
            "models": dict(Counter(c.get("model") for c in calls)),
        },
    }


def compare(base, treatment):
    assert set(base) == set(treatment)
    keys = sorted(
        k
        for k in base
        if base[k]["execution_status"] == treatment[k]["execution_status"] == "complete"
    )
    b, t = [base[k] for k in keys], [treatment[k] for k in keys]
    grouped = {}
    for left, right in zip(b, t):
        assert len(left["no_answer_correct"]) == len(right["no_answer_correct"])
        counts = grouped.setdefault(left["session_id"], [0, 0, 0])
        counts[0] += sum(left["no_answer_correct"])
        counts[1] += sum(right["no_answer_correct"])
        counts[2] += len(left["no_answer_correct"])
    data = np.array(list(grouped.values()))
    rng = np.random.default_rng(1729)
    draws = data[rng.integers(0, len(data), size=(10000, len(data)))].sum(axis=1)
    deltas = (draws[:, 1] - draws[:, 0]) / draws[:, 2]
    interval = np.quantile(deltas, [0.025, 0.975]).tolist()
    return {
        "matched_complete_observations": len(keys),
        "excluded_observations": len(base) - len(keys),
        "baseline": {name: fraction(b, name) for name in METRICS},
        "treatment": {name: fraction(t, name) for name in METRICS},
        "no_answer_query_micro_bootstrap": {
            "estimate": float((data[:, 1].sum() - data[:, 0].sum()) / data[:, 2].sum()),
            "interval_95": interval,
            "session_clusters": len(data),
            "resamples": 10000,
            "seed": 1729,
        },
        "harness_observation_means": compare_observation_metrics(
            {"raw_outputs": list(base.values())},
            {"raw_outputs": list(treatment.values())},
            config=ExperimentConfig(repetitions=3),
        ),
    }


def no_answer_audit(base, treatment, corpus):
    changes, all_facts = [], []
    reverse, scope_failures, forgotten_detail, forgotten_queries, forgotten_nonempty = 0, 0, 0, 0, 0
    for key in sorted(base):
        b, t = base[key], treatment[key]
        queries = [q for q in corpus[key[0]]["queries"] if q["kind"] == "no_answer"]
        get_ops = lambda row: {
            op["query_id"]: op
            for op in row["raw_output"]["operations"]
            if op["operation"] == "retrieve"
        }
        bo, to = get_ops(b), get_ops(t)
        assert [not bo[q["query_id"]]["facts"] for q in queries] == b["no_answer_correct"]
        assert [not to[q["query_id"]]["facts"] for q in queries] == t["no_answer_correct"]
        for q in queries:
            before, after = bo[q["query_id"]]["facts"], to[q["query_id"]]["facts"]
            if before and not after:
                reverse += 1
            if "forgotten" in q["query_id"]:
                forgotten_queries += 1
                forgotten_nonempty += bool(after)
                forgotten_detail += any("paper checklist" in f["content"].lower() for f in after)
            if before or not after:
                continue
            record = {
                "session_id": key[0],
                "repetition": key[1],
                "query_id": q["query_id"],
                "query": q["text"],
                "returned": [],
            }
            for fact in after:
                content = fact["content"]
                category = (
                    "passing_status"
                    if "first check passed" in content
                    else "contextual_capture" if "keep this in mind" in content else "other"
                )
                item = {
                    "content": content,
                    "category": category,
                    "semantic": fact["scores"].get("semantic"),
                }
                record["returned"].append(item)
                all_facts.append(item)
                scope_failures += not fact["scores"].get("scope_match", False)
            changes.append(record)
    scores = [f["semantic"] for f in all_facts if f["semantic"] is not None]
    return {
        "empty_to_nonempty": len(changes),
        "nonempty_to_empty": reverse,
        "sessions": len({r["session_id"] for r in changes}),
        "returned_facts": len(all_facts),
        "categories": dict(Counter(f["category"] for f in all_facts)),
        "semantic_min": min(scores),
        "semantic_max": max(scores),
        "scope_failures": scope_failures,
        "forgotten_queries": forgotten_queries,
        "forgotten_nonempty": forgotten_nonempty,
        "forgotten_detail_returned": forgotten_detail,
        "changes_by_query_type": dict(
            Counter("post_forget" if "forgotten" in r["query_id"] else "ordinary" for r in changes)
        ),
        "changes": changes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--source-full", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        name: args.inputs / f"{name}.jsonl"
        for name in ("original_baseline", "original_full", "source_baseline", "judged_raw")
    }
    rows = {
        name: [json.loads(line) for line in path.read_text().splitlines()]
        for name, path in paths.items()
    }
    paths["judged_report"] = args.inputs / "judged_report.json"
    paths["source_full_report"] = args.source_full
    paths["corpus"] = args.corpus
    report = json.loads(paths["judged_report"].read_text())
    assert index(rows["judged_raw"]) == index(report["raw_outputs"]), "Raw/report mismatch"
    source_report = json.loads(args.source_full.read_text())
    rows["source_full"] = source_report["raw_outputs"]
    indices = {name: index(value) for name, value in rows.items()}
    assert all(len(value) == 600 for value in indices.values())
    corpus = {
        r["session_id"]: r
        for line in args.corpus.read_text().splitlines()
        if "session_id" in (r := json.loads(line))
    }
    result = {
        "input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "raw_report_cross_check": "All 600 observations match as full JSON objects.",
        "manifest": report["run_manifest"],
        "profiles": {name: summarize(value) for name, value in rows.items()},
        "matched_comparisons": {
            name: compare(indices[base], indices["judged_raw"])
            for name, base in (
                ("original_baseline_to_repaired", "original_baseline"),
                ("source_full_to_repaired", "source_full"),
                ("original_full_to_repaired", "original_full"),
            )
        },
        "baseline_metric_differences": {
            name: sum(
                indices["original_baseline"][k][name] != indices["source_baseline"][k][name]
                for k in indices["original_baseline"]
            )
            for name in METRICS
        },
        "no_answer_audit": no_answer_audit(
            indices["original_baseline"], indices["judged_raw"], corpus
        ),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "profiles": result["profiles"],
                "baseline_metric_differences": result["baseline_metric_differences"],
                "comparisons": {
                    k: {
                        n: v[n]
                        for n in (
                            "matched_complete_observations",
                            "baseline",
                            "treatment",
                            "no_answer_query_micro_bootstrap",
                        )
                    }
                    for k, v in result["matched_comparisons"].items()
                },
                "no_answer_audit": {
                    k: v for k, v in result["no_answer_audit"].items() if k != "changes"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
