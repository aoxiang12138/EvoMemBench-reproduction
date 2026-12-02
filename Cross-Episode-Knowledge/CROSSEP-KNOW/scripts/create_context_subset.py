#!/usr/bin/env python3
"""Select complete CL-bench contexts by category, without calling any API."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = (
    "Domain Knowledge Reasoning",
    "Empirical Discovery & Simulation",
    "Procedural Task Execution",
    "Rule System Application",
)


def create_subset(source: Path, contexts_per_category: int, seed: int):
    raw = source.read_bytes()
    records = []
    groups = defaultdict(list)
    context_categories = {}
    task_ids = set()
    for line_number, line in enumerate(raw.splitlines(keepends=True), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        metadata = row["metadata"]
        context_id = metadata["context_id"]
        category = metadata["context_category"]
        task_id = metadata["task_id"]
        if not isinstance(context_id, str) or not context_id:
            raise ValueError(f"Invalid context_id on line {line_number}")
        if category not in CATEGORIES:
            raise ValueError(f"Unexpected category on line {line_number}: {category}")
        if task_id in task_ids:
            raise ValueError(f"Duplicate task_id: {task_id}")
        task_ids.add(task_id)
        if context_id in context_categories and context_categories[context_id] != category:
            raise ValueError(f"Context appears in multiple categories: {context_id}")
        context_categories[context_id] = category
        records.append((context_id, line))
        groups[context_id].append(task_id)

    rng = random.Random(seed)
    selected = set()
    summary = {}
    for category in CATEGORIES:
        candidates = sorted(c for c, cat in context_categories.items() if cat == category)
        if len(candidates) < contexts_per_category:
            raise ValueError(
                f"{category}: requested {contexts_per_category} contexts, "
                f"but only {len(candidates)} available"
            )
        chosen = sorted(rng.sample(candidates, contexts_per_category))
        selected.update(chosen)
        summary[category] = {
            "source_contexts": len(candidates),
            "source_samples": sum(len(groups[c]) for c in candidates),
            "selected_contexts": len(chosen),
            "selected_samples": sum(len(groups[c]) for c in chosen),
            "contexts": [
                {"context_id": c, "sample_count": len(groups[c]), "task_ids": groups[c]}
                for c in chosen
            ],
        }

    # Keep the original JSON text and global ordering; never shuffle episodes.
    output = b"".join(line for c, line in records if c in selected)
    manifest = {
        "source_file": source.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "subset_sha256": hashlib.sha256(output).hexdigest(),
        "seed": seed,
        "contexts_per_category": contexts_per_category,
        "selection": "sorted categories and context IDs, random.Random(seed).sample",
        "order": "original source sample order",
        "purpose": "balanced pilot subset; not a representative full-dataset Overall estimate",
        "source_samples": len(records),
        "source_contexts": len(groups),
        "selected_samples": sum(len(groups[c]) for c in selected),
        "selected_contexts": len(selected),
        "categories": summary,
    }
    return output, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TASK_ROOT / "CL-bench_context_ge5.jsonl")
    parser.add_argument("--contexts-per-category", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Output JSONL; defaults beside input")
    args = parser.parse_args()
    if args.contexts_per_category < 1:
        parser.error("--contexts-per-category must be positive")
    output_path = args.output or args.input.with_name(
        f"{args.input.stem}_ctx{args.contexts_per_category}percat_seed{args.seed}.jsonl"
    )
    manifest_path = output_path.with_suffix(".manifest.json")
    if output_path.resolve() == args.input.resolve() or manifest_path.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the input dataset")
    try:
        data, manifest = create_subset(args.input, args.contexts_per_category, args.seed)
        manifest_data = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
        artifacts = [(output_path, data), (manifest_path, manifest_data)]
        # Re-running the same selection is safe; refuse to replace different data.
        for path, content in artifacts:
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"Refusing to overwrite different content: {path}")
        for path, content in artifacts:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(content)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Source: {manifest['source_samples']} samples / {manifest['source_contexts']} contexts")
    print(f"Subset: {manifest['selected_samples']} samples / {manifest['selected_contexts']} contexts")
    for category, details in manifest["categories"].items():
        print(f"  {category}: {details['selected_samples']} samples / {details['selected_contexts']} contexts")
    print(f"Dataset: {output_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
