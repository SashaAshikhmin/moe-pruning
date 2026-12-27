import hashlib
import json
from pathlib import Path


def text_hash(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def split_for_hash(digest):
    return "eval" if int(digest[:16], 16) % 10 == 0 else "calibration"


def document_chunks(ids, tokenizer, sequence_length):
    prefix = tokenizer.bos_token_id
    if prefix is None:
        prefix = tokenizer.eos_token_id
    if prefix is None or sequence_length < 3:
        raise ValueError("Need BOS or EOS token and sequence_length >= 3")
    width = sequence_length - 2
    for start in range(0, len(ids), width):
        part = ids[start:start + width]
        tokens = [prefix] + part
        mask = [False] + [True] * len(part)
        if start + width >= len(ids) and tokenizer.eos_token_id is not None:
            tokens.append(tokenizer.eos_token_id)
            mask.append(False)
        yield tokens, mask


def calibration_subset(source, output, quotas):
    remaining = dict(quotas)
    if not remaining or any(not isinstance(n, int) or n < 0 for n in remaining.values()):
        raise ValueError("Provide nonnegative integer quotas per domain")
    with open(source) as stream, open(output, "x") as target:
        for line in stream:
            row = json.loads(line)
            domain = row["domain"]
            if domain not in remaining:
                raise ValueError(f"Missing quota for {domain}")
            if remaining[domain] == 0:
                continue
            positions = [i for i, active in enumerate(row["text_mask"]) if active]
            count = min(len(positions), remaining[domain])
            if not count:
                continue
            if count < len(positions):
                end = positions[count - 1] + 1
                row["input_ids"] = row["input_ids"][:end]
                row["text_mask"] = row["text_mask"][:end]
            remaining[domain] -= count
            target.write(json.dumps(row) + "\n")
    if any(remaining.values()):
        raise ValueError(f"Source has fewer tokens than requested: {remaining}")


def prepare_data(tokenizer, sources, output, seed=42, sequence_length=2048, buffer_size=10000):
    from datasets import load_dataset
    from .runtime import CACHE_ROOT

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Data output directory must be empty")
    seen = set()
    manifest = {"seed": seed, "sequence_length": sequence_length, "buffer_size": buffer_size,
                "tokenizer": tokenizer.name_or_path, "sources": sources, "documents": [],
                "split_rule": "sha256(normalized_text)[:16] % 10 == 0 => eval"}
    streams = {split: (output / f"{split}.jsonl").open("w") for split in ("calibration", "eval")}
    try:
        for source in sources:
            print(f"Preparing {source['domain']}: {source['path']}", flush=True)
            revision = source["revision"]
            if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
                raise ValueError("Use immutable 40-character dataset commit hashes")
            remaining = {split: int(source[f"{split}_tokens"]) for split in streams}
            if any(value < 0 for value in remaining.values()):
                raise ValueError("Token quotas cannot be negative")
            document_limit = source.get("max_document_tokens")
            if document_limit is not None and (not isinstance(document_limit, int) or document_limit < 1):
                raise ValueError("max_document_tokens must be a positive integer")
            dataset = load_dataset(source["path"], name=source.get("name"), revision=revision,
                                   split=source.get("split", "train"), streaming=True,
                                   cache_dir=str(CACHE_ROOT / "datasets"))
            dataset = dataset.shuffle(seed=seed, buffer_size=buffer_size)
            for record in dataset:
                if not any(remaining.values()):
                    break
                text = record[source.get("text_field", "text")]
                digest = text_hash(text)
                if digest in seen:
                    continue
                seen.add(digest)
                split = split_for_hash(digest)
                if remaining[split] == 0:
                    continue
                limit = min(remaining[split], document_limit or remaining[split])
                ids = tokenizer(text, add_special_tokens=False)["input_ids"][:limit]
                if not ids:
                    continue
                remaining[split] -= len(ids)
                manifest["documents"].append({"hash": digest, "domain": source["domain"],
                                              "split": split, "tokens": len(ids)})
                for tokens, mask in document_chunks(ids, tokenizer, sequence_length):
                    row = {"input_ids": tokens, "text_mask": mask, "document_hash": digest,
                           "domain": source["domain"]}
                    streams[split].write(json.dumps(row) + "\n")
            if any(remaining.values()):
                raise ValueError(f"Source exhausted before reaching quotas: {remaining}")
            print(f"Completed {source['domain']}", flush=True)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        for stream in streams.values():
            stream.close()
