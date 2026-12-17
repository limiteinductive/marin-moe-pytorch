#!/usr/bin/env python3
"""Stage pinned Marin-compatible training and evaluation document arrays.

No raw dataset scripts are executed (proof-pile-2's loader references mutable
main URLs). Shard reads and tokenizer dispatch are bounded, ordered streams.
A source's metadata sidecar is its commit marker; manifests are published only
after all their sources have committed.
"""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import multiprocessing
import fcntl
import gzip
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import struct
import sys
import tarfile
import tempfile
from threading import Lock
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse, quote

import numpy as np

# Support execution from the repository without an editable installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
TOKENIZER = "NousResearch/Meta-Llama-3.1-8B"
TOKENIZER_REVISION = "1f47e50cdbe8"
VOCAB_SIZE = 128256
BOS_ID, EOS_ID = 128000, 128001
CC_BASE = "https://data.commoncrawl.org/"
CC_INDEX = CC_BASE + "contrib/Nemotron/Nemotron-CC/data-jsonl.paths.gz"
CC_MARKERS = {
    "hq_actual": "quality=high/kind=actual/",
    "hq_synth": "quality=high/kind=synthetic/",
    "medium_high": "quality=medium-high/",
    "medium": "quality=medium/",
    "medium_low": "quality=medium-low/",
    "low_actual": "quality=low/kind=actual/",
    "low_synth": "quality=low/kind=synthetic/",
}
STARCODER = "bigcode/starcoderdata"
STARCODER_REVISION = "9fc30b578ced"
STARCODER_SPLIT_LANGUAGES = ("python", "cpp", "rust", "javascript", "go")
PROOFPILE = "EleutherAI/proof-pile-2"
PROOFPILE_REVISION = "901a9273a770"
PALOMA = "allenai/paloma"
PALOMA_REVISION = "65cd6fc59dba"
PALOMA_CONFIGS = {
    "4chan": "4chan_meta_sep",
    **{
        name: name
        for name in (
            "c4_100_domains",
            "c4_en",
            "dolma-v1_5",
            "dolma_100_programing_languages",
            "dolma_100_subreddits",
            "falcon-refinedweb",
            "gab",
            "m2d2_s2orc_unsplit",
            "m2d2_wikipedia_unsplit",
            "manosphere_meta_sep",
            "mc4",
            "ptb",
            "redpajama",
            "twitterAAE_HELM_fixed",
            "wikitext_103",
        )
    },
}
UNCHEATABLE = "https://github.com/ziqing-huang/uncheatable_eval"
UNCHEATABLE_REVISION = "185c463882a8ae0f203e51ae5852d8cf4fe299cf"
UNCHEATABLE_DOMAINS = (
    "wikipedia_english",
    "github_python",
    "github_cpp",
    "bbc_news",
    "arxiv_physics",
    "arxiv_computer_science",
    "ao3_english",
)
MANIFESTS = {"eval": "eval_manifest.json", "train": "manifest_branch_a.json"}
SEED = 42
DEFAULT_TRAIN_TOKENS = 15_800_000_000
MIN_SOURCE_TOKENS = 2_000_000
CHUNK = 8 * 1024 * 1024


def allocate_targets(weights, total, *, min_tokens=MIN_SOURCE_TOKENS):
    """Lower-bounded Hamilton apportionment; do not inflate the total.

    Clamp undersupplied sources to the floor, then redistribute the remaining
    tokens proportionally among unclamped sources.
    """
    if (
        min_tokens < 0
        or total < min_tokens * len(weights)
        or not weights
        or any(w <= 0 for w in weights.values())
    ):
        raise ValueError("Total cannot satisfy positive per-source token floors")
    active = {k: Fraction(str(w)) for k, w in weights.items()}
    counts = {}
    remaining = total
    while active:
        denom = sum(active.values())
        quotas = {k: remaining * w / denom for k, w in active.items()}
        below = [k for k, q in quotas.items() if q < min_tokens]
        if not below:
            counts.update({k: int(q) for k, q in quotas.items()})
            for k in sorted(quotas, key=lambda k: quotas[k] - counts[k], reverse=True)[
                : total - sum(counts.values())
            ]:
                counts[k] += 1
            break
        for k in below:
            counts[k] = min_tokens
            remaining -= min_tokens
            del active[k]
    return {k: counts[k] for k in weights}


def _cc_url(path):
    path = path.strip()
    if path.startswith(CC_BASE):
        return path
    if path.startswith("contrib/Nemotron/Nemotron-CC/"):
        return CC_BASE + path
    raise ValueError("Unexpected CommonCrawl index entry")


def filter_cc_shards(paths, bucket):
    marker = "/" + CC_MARKERS[bucket]
    return [p for p in paths if marker in "/" + p and p.endswith(".jsonl.zstd")]


QUANTUM_TOKENS = {
    "cc": 10_000_000,
    "starcoder": 7_000_000,
    "proofpile": 2_000_000,
}
TRAIN_NAMES = set(CC_MARKERS) | {"starcoder", "proofpile"}


@dataclass(frozen=True)
class StratumSpec:
    name: str
    weight: Fraction | int
    shards: tuple[tuple[str, str], ...]
    min_quantum_tokens: int
    children: tuple["StratumSpec", ...] = ()
    calibration: dict | None = None


def verify_source_diversity(name, info):
    # Keep heavyweight package imports out of spawned tokenizer workers.
    from marin_moe.mixture import verify_source_diversity as verify

    return verify(name, info)


def round_robin_by_group(items, rng):
    by_group = defaultdict(list)
    for group, shard in sorted(set(items)):
        by_group[group].append((group, shard))
    groups = sorted(by_group)
    rng.shuffle(groups)
    queues = []
    for group in groups:
        rng.shuffle(by_group[group])
        queues.append(deque(by_group[group]))
    ordered = []
    while queues:
        next_queues = []
        for q in queues:
            ordered.append(q.popleft())
            if q:
                next_queues.append(q)
        queues = next_queues
    return tuple(ordered)


def partition_starcoder_shards(shards):
    """Keep the original training subset for the five split languages."""
    grouped = defaultdict(list)
    for path in sorted(set(shards)):
        grouped[PurePosixPath(path).parts[0]].append(path)
    result = []
    for lang, files in grouped.items():
        if lang in STARCODER_SPLIT_LANGUAGES:
            random.Random(f"starcoder_ab_v2:{STARCODER_REVISION}:{lang}").shuffle(files)
            files = files[::2]
        result.extend(files)
    return result


def _validate_pilot_row(row, path):
    full_b, rep_b, tok = row
    if (
        not all(math.isfinite(v) for v in row)
        or not 0 < rep_b <= full_b
        or tok < 0
        or (tok == 0 and rep_b < full_b)
    ):
        raise ValueError(f"Empty or invalid token density pilot: {path}")
    return tok > 0


def calibrate_volume(paths, pilot, seed, *, sizes=None):
    """Estimate token volume from up to two deterministic nonempty pilots.

    A fully read empty shard is skipped; a partial pilot with no tokens
    cannot establish that the shard is empty and fails closed.
    """
    paths = sorted(set(paths))
    sample, rows = [], []
    inspected_bytes = inspected_count = 0
    for path in _shuffle(paths, seed):
        row = pilot(path)
        nonempty = _validate_pilot_row(row, path)
        inspected_bytes += row[0]
        inspected_count += 1
        if nonempty:
            sample.append(path)
            rows.append(row)
            if len(rows) == 2:
                break
    if not rows:
        raise ValueError(f"Empty or invalid token density pilot: {seed}")
    sample_bytes = sum(row[1] for row in rows)
    sample_tokens = sum(row[2] for row in rows)
    upstream = (
        sum(sizes[p] for p in paths)
        if sizes is not None
        else inspected_bytes * len(paths) / inspected_count
    )
    density = sample_tokens / sample_bytes
    return dict(
        upstream_compressed_bytes=upstream,
        sample_compressed_bytes=sample_bytes,
        sample_tokens=sample_tokens,
        sampled_shards=sample,
        calibrated_tokens_per_byte=density,
        estimated_tokens=upstream * density,
    )


def combine_calibration(children):
    upstream = sum(c.calibration["upstream_compressed_bytes"] for c in children)
    estimated = sum(c.calibration["estimated_tokens"] for c in children)
    return dict(
        upstream_compressed_bytes=upstream,
        sample_compressed_bytes=sum(
            c.calibration["sample_compressed_bytes"] for c in children
        ),
        sample_tokens=sum(c.calibration["sample_tokens"] for c in children),
        sampled_shards=[p for c in children for p in c.calibration["sampled_shards"]],
        calibrated_tokens_per_byte=estimated / upstream,
        estimated_tokens=estimated,
        children={c.name: c.calibration for c in children},
    )


def _calibrated_weight(cal):
    return Fraction(str(cal["estimated_tokens"]))


def starcoder_strata(files, seed, pilot):
    name = "starcoder"
    grouped, full = defaultdict(list), defaultdict(list)
    for path in sorted(files):
        full[PurePosixPath(path).parts[0]].append(path)
    for path in partition_starcoder_shards(files):
        grouped[PurePosixPath(path).parts[0]].append(("", path))
    if set(grouped) != set(full):
        raise ValueError("Missing StarCoder language partition")
    strata = []
    for lang in sorted(grouped):
        cal = calibrate_volume(
            full[lang], pilot, f"{STARCODER_REVISION}:{lang}", sizes=files
        )
        strata.append(
            StratumSpec(
                lang,
                _calibrated_weight(cal),
                round_robin_by_group(
                    grouped[lang], random.Random(f"{seed}:{name}:{lang}")
                ),
                QUANTUM_TOKENS[name],
                calibration=cal,
            )
        )
    return tuple(strata)


def _cc_stratum_key(path):
    parts = PurePosixPath(urlparse(path).path).parts
    quality_idx = next(
        (i for i, part in enumerate(parts) if part.startswith("quality=")), None
    )
    if quality_idx is None:
        raise ValueError(f"No quality stratum in CC index entry: {path}")
    subkind = (
        "/".join(
            part
            for part in parts[quality_idx + 1 : -1]
            if part.startswith(("kind=", "kind2="))
        )
        or "all"
    )
    dump = re.search(r"CC-MAIN-\d{4}-\d{2}", path)
    if dump is None:
        raise ValueError(f"No CC-MAIN crawl dump in CC index entry: {path}")
    return subkind, dump.group()


def _prefetch_cc_cells(cells, pilot, prefetch):
    """Fetch only the next needed pilots for each cell, replacing empty ones.

    Each round follows the same independent seeded ordering as calibration.
    A round cannot request more than the number of nonempty pilots still
    needed in that cell, including when some samples are already cached.
    """
    pending = {
        (kind, dump): iter(_shuffle(paths, f"cc:{kind}:{dump}"))
        for (kind, dump), paths in sorted(cells.items())
    }
    needed = dict.fromkeys(pending, 2)
    while pending:
        batch = []
        for key, candidates in list(pending.items()):
            for _ in range(needed[key]):
                path = next(candidates, None)
                if path is None:
                    del pending[key]
                    break
                batch.append((key, path))
        prefetch([path for _, path in batch])
        for key, path in batch:
            if _validate_pilot_row(pilot(path), path):
                needed[key] -= 1
            if needed[key] == 0:
                pending.pop(key, None)


def cc_strata(paths, name, seed, pilot, *, prefetch=None):
    cells = defaultdict(list)
    for path in sorted(set(filter_cc_shards(paths, name))):
        cells[_cc_stratum_key(path)].append(path)
    if prefetch is not None:
        _prefetch_cc_cells(cells, pilot, prefetch)
    groups = defaultdict(list)
    q = QUANTUM_TOKENS["cc"]
    for (kind, dump), full in sorted(cells.items()):
        cal = calibrate_volume(full, pilot, f"cc:{kind}:{dump}")
        files = list(full)
        if name in ("hq_actual", "hq_synth"):
            random.Random(f"cc_ab_v2:{kind}:{dump}").shuffle(files)
            files = files[::2]
        random.Random(f"{seed}:{name}:{kind}:{dump}").shuffle(files)
        groups[kind].append(
            StratumSpec(
                dump,
                _calibrated_weight(cal),
                tuple((dump, path) for path in files),
                q,
                calibration=cal,
            )
        )
    if not groups:
        raise ValueError(f"Missing Nemotron strata in {name}")
    strata = []
    for kind, children in sorted(groups.items()):
        cal = combine_calibration(children)
        weighted = [
            (Fraction(2 * i + 1, 2) / child.weight, child.name, pair)
            for child in children
            for i, pair in enumerate(child.shards)
        ]
        shards = tuple(pair for _, _, pair in sorted(weighted))
        if not shards:
            raise ValueError(f"Missing Nemotron subkind partition in {name}")
        strata.append(
            StratumSpec(kind, _calibrated_weight(cal), shards, q, tuple(children), cal)
        )
    return tuple(strata)


def proofpile_strata(files, seed, pilot):
    weights = {
        "arxiv": Fraction("29.0"),
        "open-web-math": Fraction("14.7"),
        "algebraic-stack": Fraction("11.0"),
    }
    grouped = defaultdict(list)
    langs = defaultdict(list)
    for path, size in sorted(files.items()):
        p = PurePosixPath(path)
        components = [part for part in p.parts[:-1] if part in weights]
        if len(components) != 1:
            raise ValueError(f"Unknown Proof-Pile stratum: {path}")
        name = components[0]
        group = ""
        if name == "algebraic-stack":
            group = re.sub(r"[0-9]*\.jsonl\.zst$", "", p.name)
            if group == p.name or not group:
                raise ValueError(f"Unknown algebraic-stack language: {path}")
            langs[group].append((group, path))
        grouped[name].append((group, path))
    if set(grouped) != set(weights):
        raise ValueError("Missing Proof-Pile stratum")
    q = QUANTUM_TOKENS["proofpile"]
    children = []
    for lang in sorted(langs):
        cal = calibrate_volume(
            [p for _, p in langs[lang]],
            pilot,
            f"{PROOFPILE_REVISION}:{lang}",
            sizes=files,
        )
        children.append(
            StratumSpec(
                lang,
                _calibrated_weight(cal),
                round_robin_by_group(
                    langs[lang], random.Random(f"{seed}:proofpile:{lang}")
                ),
                q,
                calibration=cal,
            )
        )
    strata = []
    for name in sorted(weights):
        cal = (
            combine_calibration(children)
            if name == "algebraic-stack"
            else calibrate_volume(
                [p for _, p in grouped[name]],
                pilot,
                f"{PROOFPILE_REVISION}:{name}",
                sizes=files,
            )
        )
        strata.append(
            StratumSpec(
                name,
                weights[name],
                round_robin_by_group(
                    grouped[name], random.Random(f"{seed}:proofpile:{name}")
                ),
                q,
                tuple(children) if name == "algebraic-stack" else (),
                cal,
            )
        )
    return tuple(strata)


def _shuffle(shards, seed):
    shuffled = sorted(set(shards))
    random.Random(seed).shuffle(shuffled)
    return shuffled


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _list_sha(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def _fsync_dir(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(path, value, *, sort_keys=True):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, sort_keys=sort_keys)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _paths(output_dir, name):
    root = Path(output_dir).resolve()
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid source name")
    return (
        root / (name + ".bin"),
        root / (name + "_offsets.npy"),
        root / (name + ".meta.json"),
    )


def _config(tokens, offsets):
    return {"path": str(tokens), "offsets": str(offsets)}


def _valid_offsets(offsets, count, tokens):
    if offsets.dtype != np.dtype("<i8") or offsets.shape != (count + 1,):
        return False
    if offsets[0] != 0 or offsets[-1] != tokens:
        return False
    from marin_moe.data import _valid_offsets as valid_offsets

    return valid_offsets(offsets, tokens, strict=True)


def validate_source(output_dir, name, identity, target_tokens=None, *, min_docs=1):
    """Return loader config iff complete metadata, payload hashes and geometry match."""
    tokens, offsets, meta = _paths(output_dir, name)
    try:
        info = json.loads(meta.read_text())
        if name in TRAIN_NAMES or "diversity" in info:
            verify_source_diversity(name, info)
        elif info["format_version"] != 3:
            return None
        if (
            info["identity"] != identity
            or info["target_tokens"] != target_tokens
            or info["min_docs"] != min_docs
            or info["documents"] < min_docs
            or info["tokens"] <= 0
            or (target_tokens is not None and info["tokens"] < target_tokens)
            or info["token_bytes"] != 4 * info["tokens"]
            or tokens.stat().st_size != info["token_bytes"]
            or offsets.stat().st_size != info["offset_bytes"]
            or _sha(tokens) != info["token_sha256"]
            or _sha(offsets) != info["offset_sha256"]
        ):
            return None
        array = np.load(offsets, mmap_mode="r", allow_pickle=False)
        if not _valid_offsets(array, info["documents"], info["tokens"]):
            return None
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError):
        return None
    return _config(tokens, offsets)


def _batch_texts(
    documents, max_documents=256, max_bytes=2 * 1024 * 1024, *, keep_empty=False
):
    batch, size = [], 0
    for text in documents:
        if not isinstance(text, str):
            raise ValueError("Document text must be a string")
        if not text and not keep_empty:
            continue
        n = len(text.encode("utf-8"))
        if batch and (len(batch) >= max_documents or size + n > max_bytes):
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += n
    if batch:
        yield batch


def write_source(
    output_dir,
    name,
    documents,
    encode_batches,
    identity,
    target_tokens=None,
    resume=False,
    *,
    min_docs=1,
    exclude_hashes=None,
    strata=None,
    open_shard_docs=None,
    diversity_scheme=None,
    levanter=False,
):
    """Commit token IDs (.bin), NPY offsets and hash/identity sidecar.

    Whole documents are retained; a target can be overshot by the final
    document(s), including those needed for the rank floor. A short source
    fails instead of cycling or silently changing the data mixture.
    """
    tokens, offsets, meta = _paths(output_dir, name)
    tokens.parent.mkdir(parents=True, exist_ok=True)
    if min_docs < 1 or (target_tokens is not None and target_tokens < 1):
        raise ValueError("Positive source target and minimum document count required")
    if levanter and not name.startswith("levanter_"):
        raise ValueError("Levanter encoding is restricted to separate eval sources")
    if name in TRAIN_NAMES and strata is None:
        raise ValueError(f"{name}: training sources require stratified staging")
    if strata is not None and (
        target_tokens is None or open_shard_docs is None or not diversity_scheme
    ):
        raise ValueError(
            "Stratified staging requires target, shard reader and diversity scheme"
        )
    if resume:
        config = validate_source(
            output_dir, name, identity, target_tokens, min_docs=min_docs
        )
        if config is not None:
            return config
    # Invalidate the commit before touching payloads. A crash cannot bless
    # mixed-generation files. The temporary directory is on the same FS.
    meta.unlink(missing_ok=True)
    _fsync_dir(tokens.parent)
    count = n_tokens = excluded = 0
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory(
        prefix=name + ".", suffix=".tmp", dir=tokens.parent
    ) as directory:
        directory = Path(directory)
        token_tmp = directory / tokens.name
        offset_tmp = directory / offsets.name
        raw_offsets = directory / "offsets.raw"
        token_counts, doc_counts, shard_counts = {}, {}, {}
        groups_seen = set()
        secondary_counts = defaultdict(int)
        cell_counts = defaultdict(lambda: defaultdict(int))
        try:
            with token_tmp.open("wb") as binf, raw_offsets.open("wb") as raw:
                raw.write(struct.pack("<q", 0))

                def consume(doc_stream, stop, record=None):
                    nonlocal count, n_tokens, excluded
                    encoded = iter(
                        encode_batches(_batch_texts(doc_stream, keep_empty=levanter))
                    )
                    try:
                        for batch in encoded:
                            for ids in batch:
                                if not len(ids) and not levanter:
                                    continue
                                arr = np.asarray(ids)
                                if (
                                    arr.ndim != 1
                                    or not arr.size
                                    or arr.dtype.kind not in "iu"
                                    or arr.min() < 0
                                    or arr.max() >= VOCAB_SIZE
                                ):
                                    raise ValueError("Invalid token IDs")
                                if levanter:
                                    if arr[0] != BOS_ID or arr[-1] != EOS_ID:
                                        raise ValueError("Missing Levanter BOS/EOS")
                                elif (arr == BOS_ID).any() or (arr == EOS_ID).any():
                                    raise ValueError(
                                        "Invalid content token IDs or embedded BOS/EOS"
                                    )
                                payload = arr.astype("<i4", copy=False).tobytes()
                                if (
                                    exclude_hashes is not None
                                    and hashlib.sha256(payload).digest()
                                    in exclude_hashes
                                ):
                                    excluded += 1
                                    continue
                                binf.write(payload)
                                h.update(payload)
                                n_tokens += len(arr)
                                count += 1
                                raw.write(struct.pack("<q", n_tokens))
                                if record:
                                    record(len(arr))
                                if stop():
                                    return
                    finally:
                        # Close (or drain) this one shard before opening another.
                        close = getattr(encoded, "close", None)
                        if close:
                            close()
                        close = getattr(doc_stream, "close", None)
                        if close:
                            close()

                def consume_strata(specs, goal):
                    # Round robin across top-level strata, with a nested round
                    # robin across algebraic-stack languages. No stream is
                    # suspended across visits: every shard reader is closed.
                    seed = identity.get("seed", 42)
                    top = sorted(specs, key=lambda spec: spec.name)
                    random.Random(f"{seed}:{name}:strata").shuffle(top)
                    quotas = allocate_targets(
                        {s.name: s.weight for s in top}, goal, min_tokens=1
                    )
                    states = {}
                    for spec in top:
                        leaves = sorted(spec.children or (spec,), key=lambda c: c.name)
                        random.Random(f"{seed}:{name}:{spec.name}:children").shuffle(
                            leaves
                        )
                        leaf_quotas = allocate_targets(
                            {c.name: c.weight for c in leaves},
                            quotas[spec.name],
                            min_tokens=0,
                        )
                        states[spec.name] = deque(
                            {
                                "spec": leaf,
                                "goal": leaf_quotas[leaf.name],
                                "tokens": 0,
                                "next": 0,
                                "parent": spec.name,
                            }
                            for leaf in leaves
                        )
                    all_states = [st for queue in states.values() for st in queue]

                    def has_shards(st):
                        return st["next"] < len(st["spec"].shards)

                    def remaining(st):
                        return max(0, st["goal"] - st["tokens"])

                    def redistribute(shortfall, candidates):
                        # Integer proportional redistribution across surviving
                        # strata; no cycling or rereading consumed shards.
                        if shortfall and candidates:
                            weights = {
                                i: st["spec"].weight for i, st in enumerate(candidates)
                            }
                            if shortfall < len(candidates):
                                # Remainders under one token per candidate go
                                # to the largest remaining weights.
                                order = sorted(weights, key=lambda i: (-weights[i], i))
                                for i in order[:shortfall]:
                                    candidates[i]["goal"] += 1
                            else:
                                extras = allocate_targets(
                                    weights, shortfall, min_tokens=1
                                )
                                for i, extra in extras.items():
                                    candidates[i]["goal"] += extra

                    while True:
                        progress = False
                        for parent, queue in states.items():
                            # Weighted fair service: select the least advanced
                            # leaf relative to its quota, with seeded tie order.
                            eligible = [
                                st for st in queue if has_shards(st) and remaining(st)
                            ]
                            if not eligible:
                                continue
                            st = min(
                                eligible,
                                key=lambda st: (
                                    Fraction(st["tokens"], st["goal"]),
                                    -st["goal"],
                                ),
                            )
                            queue.rotate(-queue.index(st) - 1)
                            spec = st["spec"]
                            j = st["next"]
                            secondary, shard = spec.shards[j]
                            st["next"] += 1
                            start = st["tokens"]
                            n_shards = len(spec.shards)
                            quantum = max(
                                spec.min_quantum_tokens,
                                (5 * st["goal"] + 4 * n_shards - 1) // (4 * n_shards),
                            )

                            def record(n):
                                st["tokens"] += n
                                token_counts[parent] += n
                                doc_counts[parent] += 1
                                shard_counts[shard] = shard_counts.get(shard, 0) + n
                                if secondary:
                                    groups_seen.add(secondary)
                                    secondary_counts[secondary] += n
                                    cell_counts[parent][secondary] += n

                            def stop():
                                return not remaining(st) or (
                                    j < n_shards - 1 and st["tokens"] - start >= quantum
                                )

                            consume(open_shard_docs(shard), stop, record)
                            progress = True

                        # First redistribute exhausted child shortages within
                        # their parent, then exhausted parent shortages across
                        # surviving top-level strata.
                        global_shortfall = 0
                        for queue in states.values():
                            shortfall = sum(
                                remaining(st) for st in queue if not has_shards(st)
                            )
                            for st in queue:
                                if not has_shards(st) and remaining(st):
                                    st["goal"] = st["tokens"]
                            survivors = [st for st in queue if has_shards(st)]
                            if survivors:
                                redistribute(shortfall, survivors)
                            else:
                                global_shortfall += shortfall
                        candidates = [st for st in all_states if has_shards(st)]
                        # Parent corpus weights and child byte sizes have
                        # different units. Waterfill at each level separately.
                        if global_shortfall and candidates:
                            parents = {
                                s.name: s.weight
                                for s in top
                                if any(has_shards(st) for st in states[s.name])
                            }
                            if global_shortfall < len(parents):
                                order = sorted(parents, key=lambda k: (-parents[k], k))
                                extra_by_parent = {
                                    k: 1 for k in order[:global_shortfall]
                                }
                            else:
                                extra_by_parent = allocate_targets(
                                    parents, global_shortfall, min_tokens=1
                                )
                            for parent, extra in extra_by_parent.items():
                                redistribute(
                                    extra,
                                    [st for st in states[parent] if has_shards(st)],
                                )
                        # Preserve rank floor on tiny fixtures.
                        if (
                            count < min_docs
                            and candidates
                            and not any(remaining(st) for st in candidates)
                        ):
                            redistribute(min_docs - count, candidates)
                        if not progress and not any(remaining(st) for st in candidates):
                            break

                if strata is None:
                    consume(
                        documents,
                        lambda: (
                            target_tokens is not None
                            and n_tokens >= target_tokens
                            and count >= min_docs
                        ),
                    )
                else:
                    token_counts.update(dict.fromkeys((s.name for s in strata), 0))
                    doc_counts.update(token_counts)
                    consume_strata(strata, target_tokens)
                if (
                    count < min_docs
                    or n_tokens == 0
                    or (target_tokens is not None and n_tokens < target_tokens)
                ):
                    raise ValueError(
                        f"{name}: source exhausted at {n_tokens:,} tokens / {count:,} documents"
                    )
                binf.flush()
                os.fsync(binf.fileno())
            # Stream the integer offset spool into an NPY, without retaining
            # millions of Python ints or materializing a giant offset array.
            with offset_tmp.open("wb") as dst, raw_offsets.open("rb") as src:
                np.lib.format.write_array_header_1_0(
                    dst,
                    {
                        "descr": "<i8",
                        "fortran_order": False,
                        "shape": (count + 1,),
                    },
                )
                shutil.copyfileobj(src, dst, CHUNK)
                dst.flush()
                os.fsync(dst.fileno())
            info = {
                "format_version": 3,
                "identity": identity,
                "target_tokens": target_tokens,
                "min_docs": min_docs,
                "documents": count,
                "tokens": n_tokens,
                "token_bytes": token_tmp.stat().st_size,
                "offset_bytes": offset_tmp.stat().st_size,
                "token_sha256": h.hexdigest(),
                "offset_sha256": _sha(offset_tmp),
                "excluded_eval_documents": excluded,
            }
            if strata is not None:
                from marin_moe.mixture import diversity_metadata

                all_shards = [item for spec in strata for item in spec.shards]
                secondary_weights = defaultdict(Fraction)
                for spec in strata:
                    if spec.children:
                        child_total = sum(c.weight for c in spec.children)
                        for child in spec.children:
                            secondary_weights[child.name] += (
                                spec.weight * child.weight / child_total
                            )
                info["diversity"] = diversity_metadata(
                    diversity_scheme,
                    {spec.name: spec.weight for spec in strata},
                    token_counts,
                    doc_counts,
                    shard_counts,
                    len(all_shards),
                    set(secondary_weights)
                    | {group for group, _ in all_shards if group},
                    groups_seen,
                    secondary_weights=secondary_weights,
                    secondary_counts=secondary_counts,
                    cell_counts=cell_counts,
                    calibration={s.name: s.calibration for s in strata},
                )
                verify_source_diversity(name, info)
            os.replace(token_tmp, tokens)
            os.replace(offset_tmp, offsets)
            _fsync_dir(tokens.parent)
            _atomic_json(meta, info)
        finally:
            close = getattr(documents, "close", None)
            if close:
                close()
    return _config(tokens, offsets)


_WORKER = None


def _init_tokenizer(path, levanter=False):
    global _WORKER
    from tokenizers import Tokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER = Tokenizer.from_file(str(path))
    if _WORKER.get_vocab_size(with_added_tokens=True) != VOCAB_SIZE:
        raise ValueError("Pinned tokenizer has unexpected vocabulary size")
    # Native content escapes literal special tokens. Marin recognizes them.
    if hasattr(_WORKER, "encode_special_tokens"):
        _WORKER.encode_special_tokens = not levanter
    else:
        raise RuntimeError(
            "Upgrade tokenizers to a version supporting encode_special_tokens"
        )
    _WORKER.no_padding()
    _WORKER.no_truncation()
    probe = _WORKER.encode(
        "<|begin_of_text|><|end_of_text|>", add_special_tokens=False
    ).ids
    if (
        _WORKER.token_to_id("<|begin_of_text|>") != BOS_ID
        or _WORKER.token_to_id("<|end_of_text|>") != EOS_ID
        or (levanter and probe != [BOS_ID, EOS_ID])
        or (not levanter and any(t in (BOS_ID, EOS_ID) for t in probe))
    ):
        raise ValueError("Tokenizer boundary semantics do not match staging mode")


# Marin 923b10e, processing/tokenize/_core.py enables BatchTokenizer's
# long-string workaround. Its regex \s excludes four ASCII separators that
# Python re includes. HfMarinTokenizer then bounds runs using Python re.
_WHITESPACE = re.compile(r"[^\S\x1c-\x1f]")
_LONG_RUN = re.compile(r"(?<!\s)\s{25000,}|(?<!\S)\S{25000,}")


def _levanter_pieces(text):
    start = 0
    while start < len(text):
        match = _WHITESPACE.search(text, start + 10_000)
        end = match.start() if match else len(text)
        piece = text[start:end]
        start = end
        if len(piece) <= 25_000:
            yield piece
            continue
        left = 0
        for run in _LONG_RUN.finditer(piece):
            if left < run.start():
                yield piece[left : run.start()]
            for i in range(run.start(), run.end(), 25_000):
                yield piece[i : min(i + 25_000, run.end())]
            left = run.end()
        if left < len(piece):
            yield piece[left:]


def _encode_levanter_batch(texts):
    documents = []
    for text in texts:
        ids = [BOS_ID]
        for piece in _levanter_pieces(text + " <|end_of_text|>"):
            ids.extend(_WORKER.encode(piece, add_special_tokens=False).ids)
        documents.append(ids)
    return documents


def _encode_batch(texts):
    return [e.ids for e in _WORKER.encode_batch(texts, add_special_tokens=False)]


class BatchEncoder:
    """Process pool with bounded queued batches, yielding in input order."""

    def __init__(self, tokenizer_file, workers, *, levanter=False):
        self.path, self.workers = tokenizer_file, workers
        self.levanter = levanter

    def __enter__(self):
        # Validate in parent before launching workers; parent never creates a
        # Rayon thread pool (TOKENIZERS_PARALLELISM=false).
        _init_tokenizer(self.path, self.levanter)
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_init_tokenizer,
            initargs=(self.path, self.levanter),
            mp_context=multiprocessing.get_context("spawn"),
        )
        return self

    def __exit__(self, *_):
        self.pool.shutdown(cancel_futures=True)

    def __call__(self, batches):
        pending = deque()
        process = _encode_levanter_batch if self.levanter else _encode_batch
        try:
            for batch in batches:
                pending.append(self.pool.submit(process, batch))
                if len(pending) >= 2 * self.workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
            # Do not leave old source work queued for a subsequent source.
            for future in pending:
                if not future.cancelled():
                    future.result()


def _cache_path(root, *parts):
    path = Path(root).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def download_tokenizer(cache_dir, token):
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            TOKENIZER,
            "tokenizer.json",
            revision=TOKENIZER_REVISION,
            cache_dir=_cache_path(cache_dir, "hub"),
            token=token or False,
        )
    )


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and urlparse(req.full_url).hostname != urlparse(newurl).hostname:
            redirected.remove_header("Authorization")
        return redirected


def _open_url(url, token=None, *, retry=True):
    if urlparse(url).scheme != "https":
        raise ValueError("Only HTTPS source URLs are supported")
    headers = {"User-Agent": "marin-moe-stage-data"}
    if token and urlparse(url).hostname == "huggingface.co":
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_SafeRedirect())

    def open_once():
        return opener.open(req, timeout=120)

    return _retry_network(open_once) if retry else open_once()


def _retryable(error):
    """Recognize urllib and both HF hub HTTP-client generations."""
    # HfFileSystem may translate HTTP errors to filesystem exceptions;
    # inspect an explicit cause without retrying unrelated local errors.
    while error is not None:
        if isinstance(error, urllib.error.HTTPError):
            return error.code, error.headers
        response = getattr(error, "response", None)
        if response is not None and hasattr(response, "status_code"):
            return response.status_code, response.headers
        if isinstance(
            error,
            (
                urllib.error.URLError,
                TimeoutError,
                http.client.IncompleteRead,
                ConnectionError,
            ),
        ):
            return None, None
        # huggingface_hub switched from requests to httpx. Both are optional
        # for staging CommonCrawl, so do not import either unconditionally.
        for cls in type(error).__mro__:
            if cls.__module__.partition(".")[0] in (
                "requests",
                "httpx",
                "httpcore",
            ) and cls.__name__ in (
                "ConnectionError",
                "Timeout",
                "TimeoutException",
                "NetworkError",
                "RemoteProtocolError",
                "ChunkedEncodingError",
            ):
                return None, None
        error = error.__cause__
    return False, None


def _retry_network(operation):
    rng = random.Random()
    for attempt in range(10):
        try:
            return operation()
        except Exception as error:
            status, headers = _retryable(error)
            if (
                status is not None and status not in (408, 429, 500, 502, 503, 504)
            ) or attempt == 9:
                raise
            delay = None
            retry_after = headers.get("Retry-After") if headers else None
            try:
                seconds = float(retry_after)
            except (TypeError, ValueError):
                pass
            else:
                if math.isfinite(seconds):
                    delay = min(120.0, max(1.0, seconds))
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            if delay is None:
                delay = min(60.0, float(2**attempt)) + rng.random()
            time.sleep(delay)
    raise AssertionError("unreachable")


def _download(url, path, token=None):
    if path.is_file():
        return path
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as dst, _open_url(url, token) as src:
            shutil.copyfileobj(src, dst, CHUNK)
            expected = src.headers.get("Content-Length")
            if expected is not None and dst.tell() != int(expected):
                raise OSError(
                    f"Incomplete download of {path.name}. Rerun staging to retry."
                )
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return path


def fetch_cc_paths(cache_dir):
    path = _download(
        CC_INDEX, _cache_path(cache_dir, "nemotron", "data-jsonl.paths.gz")
    )
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [_cc_url(line) for line in stream if line.strip()]


@contextmanager
def _text_stream(raw, filename):
    if filename.endswith((".zstd", ".zst")):
        import zstandard

        with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
            with io.TextIOWrapper(reader, encoding="utf-8") as text:
                yield text
                # HTTPResponse.length is the unread part of Content-Length.
                # A truncated zstd frame can otherwise look like clean EOF.
                if getattr(raw, "length", None):
                    raise OSError(f"Incomplete zstd download of {filename}")
    elif filename.endswith(".gz"):
        with gzip.open(raw, "rt", encoding="utf-8") as text:
            yield text
    else:
        with io.TextIOWrapper(raw, encoding="utf-8") as text:
            yield text


def _jsonl(raw, filename, field):
    with _text_stream(raw, filename) as text:
        for line in text:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get(field), str):
                raise ValueError(f"Unexpected document schema in {filename}")
            yield row[field]


def iter_cc_documents(paths):
    if not paths:
        raise ValueError("No matching Nemotron shards")
    for path in paths:
        url = _cc_url(path)
        with _open_url(url) as raw:
            yield from _jsonl(raw, url, "text")


PILOT_COMPRESSED_BYTES = 256 * 1024
PILOT_MAX_DECOMPRESSED_BYTES = 32 * 1024 * 1024
PILOT_PARQUET_ROWS = 200


def _pilot_tokens(texts, encoder):
    return sum(len(ids) for batch in encoder(_batch_texts(texts)) for ids in batch)


def pilot_stream(url, filename, field, encoder, token=None, *, size=None):
    """Bounded compressed prefix; tokenize only complete JSONL rows.

    Use the actual compressed representation, not re-compression of content
    text (which would omit metadata and have a different compression ratio).
    Prefix-edge truncation produces a small downward density bias.
    """

    def read_prefix():
        # Retry the entire bounded read, without nesting the opening retry.
        with _open_url(url, token, retry=False) as raw:
            advertised = (
                size if size is not None else int(raw.headers["Content-Length"])
            )
            payload = raw.read(PILOT_COMPRESSED_BYTES)
            expected = min(advertised, PILOT_COMPRESSED_BYTES)
            if len(payload) < expected:
                raise http.client.IncompleteRead(payload, expected - len(payload))
            return advertised, payload

    advertised, payload = _retry_network(read_prefix)
    if not payload or advertised < len(payload):
        raise ValueError(f"Invalid compressed pilot volume: {filename}")
    if filename.endswith((".zst", ".zstd")):
        import zstandard

        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(payload)) as reader:
            decoded = reader.read(PILOT_MAX_DECOMPRESSED_BYTES + 1)
    elif filename.endswith(".gz"):
        import zlib

        decoded = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(
            payload, PILOT_MAX_DECOMPRESSED_BYTES + 1
        )
    else:
        decoded = payload
    if len(decoded) > PILOT_MAX_DECOMPRESSED_BYTES:
        raise ValueError(f"Pilot decompression bound exceeded: {filename}")
    lines = decoded.split(b"\n")
    if len(payload) < advertised:
        lines.pop()  # potentially incomplete final record

    def texts():
        for line in lines:
            if line.strip():
                text = json.loads(line)[field]
                if not isinstance(text, str):
                    raise ValueError(f"Nonstring pilot document: {filename}")
                yield text

    return advertised, len(payload), _pilot_tokens(texts(), encoder)


PILOT_MAX_PARQUET_READ_BYTES = 128 * 1024 * 1024


class PilotCache:
    """Persist raw shard observations, not run-specific calibrated weights."""

    def __init__(self, cache_dir):
        self.path = Path(cache_dir) / "pilots_v3.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = self._read()
        self.lock = Lock()

    def _read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    @contextmanager
    def _file_lock(self):
        # Output directories have independent staging locks and can share
        # a cache. Serialize cross-process JSON updates separately.
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    @staticmethod
    def key(url, field):
        return json.dumps(
            (
                TOKENIZER,
                TOKENIZER_REVISION,
                url,
                field,
                PILOT_COMPRESSED_BYTES,
                PILOT_MAX_DECOMPRESSED_BYTES,
                PILOT_PARQUET_ROWS,
                PILOT_MAX_PARQUET_READ_BYTES,
            ),
            separators=(",", ":"),
        )

    def contains(self, url, field):
        with self.lock:
            return self.key(url, field) in self.rows

    def get(self, url, field, sample):
        key = self.key(url, field)
        with self.lock:
            if key not in self.rows:
                # Another stager may have warmed the cache since this
                # instance was constructed. Atomic replacement makes reads
                # safe without taking the interprocess writer lock.
                self.rows.update(self._read())
            if key in self.rows:
                row = tuple(self.rows[key])
                _validate_pilot_row(row, url)
                return row
        row = tuple(sample())
        _validate_pilot_row(row, url)
        with self.lock, self._file_lock():
            self.rows.update(self._read())
            # Merge rather than overwrite the other stager's observations.
            rows = {**self.rows, key: row}
            _atomic_json(self.path, rows)
            self.rows = rows
        return row


@lru_cache(maxsize=4)
def _shared_hf_filesystem(fs_class, token):
    # Reuse the directory and path-resolution caches across parquet pilots.
    return fs_class(token=token or False)


class _BoundedPilotReader(io.RawIOBase):
    """Fail closed rather than let a pathological parquet pilot read an entire shard."""

    def __init__(self, raw):
        super().__init__()
        self.raw = raw
        self.remaining = PILOT_MAX_PARQUET_READ_BYTES

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.raw.tell()

    def seek(self, offset, whence=0):
        return self.raw.seek(offset, whence)

    def read(self, size=-1):
        if size < 0 or size > self.remaining:
            raise ValueError("Parquet calibration exceeded its byte-read budget")
        result = self.raw.read(size)
        self.remaining -= len(result)
        return result

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def pilot_hf(dataset, revision, path, size, field, token, encoder):
    if not path.endswith(".parquet"):
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{quote(path, safe='/')}"
        return pilot_stream(url, path, field, encoder, token, size=size)
    # Range reads: access footer and one deterministic row group's text
    # column, without downloading the full parquet shard. Estimate token
    # volume from its known row count and sampled actual tokenizer output.
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = _shared_hf_filesystem(HfFileSystem, token)

    def read_sample():
        with fs.open(
            f"datasets/{dataset}@{revision}/{path}",
            "rb",
            block_size=256 * 1024,
            cache_type="none",
        ) as raw:
            parquet = pq.ParquetFile(_BoundedPilotReader(raw))
            n_rows = parquet.metadata.num_rows
            if n_rows == 0:
                return size, size, 0
            rng = random.Random(f"{dataset}:{revision}:{path}:pilot-v3")
            group = rng.randrange(parquet.num_row_groups)
            batch = next(
                parquet.iter_batches(
                    batch_size=PILOT_PARQUET_ROWS,
                    row_groups=[group],
                    columns=[field],
                    use_threads=False,
                )
            )
            texts = batch.column(0).to_pylist()
            represented = size * len(texts) / n_rows
            return size, represented, _pilot_tokens(texts, encoder)

    return _retry_network(read_sample)


def _hf_shards(dataset, revision, config, split, token, *, metadata=False):
    from huggingface_hub import HfApi

    api = HfApi()
    if metadata:
        siblings = _retry_network(
            lambda: api.dataset_info(
                dataset, revision=revision, token=token or False, files_metadata=True
            )
        ).siblings
        sizes = {s.rfilename: s.size for s in siblings}
        files = list(sizes)
    else:
        files = _retry_network(
            lambda: api.list_repo_files(
                dataset, repo_type="dataset", revision=revision, token=token or False
            )
        )
    suffixes = (".parquet", ".jsonl", ".jsonl.gz", ".jsonl.zst", ".jsonl.zstd")
    selected = []
    for path in files:
        p = PurePosixPath(path)
        if not path.endswith(suffixes):
            continue
        if config is not None and p.parts[0] != config:
            continue
        if (
            split not in p.parts[:-1]
            and not p.name.startswith(split + "-")
            and not p.name.startswith(split + ".")
        ):
            continue
        if dataset == STARCODER and not path.endswith(".parquet"):
            continue
        selected.append(path)
    if not selected:
        raise ValueError(
            f"No matching files for pinned {dataset}@{revision} {config or ''}/{split}"
        )
    if metadata:
        if any(type(sizes[path]) is not int or sizes[path] <= 0 for path in selected):
            raise ValueError(f"Missing pinned shard byte size in {dataset}")
        return {path: sizes[path] for path in sorted(selected)}
    return selected


def iter_hf_documents(
    dataset,
    revision,
    *,
    cache_dir,
    token,
    config=None,
    split="train",
    text_field="text",
    files=None,
):
    """Read actual files at the pin, never a dataset script with unpinned URLs."""
    if files is None:
        files = sorted(_hf_shards(dataset, revision, config, split, token))
    for filename in files:
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{quote(filename, safe='/')}"
        if filename.endswith(".parquet"):
            # Parquet needs random access; keep only one downloaded shard on
            # scratch, and iterate record batches, never materialize a table.
            import pyarrow.parquet as pq

            with tempfile.TemporaryDirectory(
                dir=cache_dir, prefix="parquet-"
            ) as directory:
                local = _download(url, Path(directory) / "part.parquet", token)
                with local.open("rb") as raw:
                    parquet = pq.ParquetFile(raw)
                    for batch in parquet.iter_batches(
                        batch_size=128, columns=[text_field], use_threads=False
                    ):
                        for value in batch.column(0):
                            text = value.as_py()
                            if not isinstance(text, str):
                                raise ValueError(
                                    f"Expected '{text_field}' string in {dataset}"
                                )
                            yield text
        else:
            with _open_url(url, token) as raw:
                yield from _jsonl(raw, filename, text_field)


def iter_uncheatable_documents(domain, cache_dir, *, strict=False):
    """Read the pinned ordered domain array directly from its archive member."""
    if domain not in UNCHEATABLE_DOMAINS:
        raise ValueError(f"Unknown Uncheatable domain {domain!r}")
    url = f"{UNCHEATABLE}/archive/{UNCHEATABLE_REVISION}.tar.gz"
    path = _download(
        url, _cache_path(cache_dir, "uncheatable", UNCHEATABLE_REVISION + ".tar.gz")
    )
    with tarfile.open(path, mode="r:gz") as archive:
        members = [
            member
            for member in archive
            if member.isfile()
            and PurePosixPath(member.name).parts[-2:]
            == ("data", f"{domain}_20250901to20250914.json")
        ]
        if len(members) != 1:
            raise ValueError(f"Expected one pinned Uncheatable JSON array for {domain}")
        with archive.extractfile(members[0]) as raw:
            rows = json.load(raw)
        if not isinstance(rows, list) or not all(isinstance(row, str) for row in rows):
            raise ValueError(f"Expected an ordered array of strings for {domain}")
        if strict and any(not row.strip() for row in rows):
            raise ValueError(f"Empty Uncheatable record in {domain}")
        yield from (row for row in rows if row)


def _source_hashes(config):
    offsets = np.load(config["offsets"], mmap_mode="r", allow_pickle=False)
    with open(config["path"], "rb", buffering=CHUNK) as tokens:
        for i in range(len(offsets) - 1):
            left = 4 * int(offsets[i + 1] - offsets[i])
            h = hashlib.sha256()
            while left:
                payload = tokens.read(min(left, CHUNK))
                if not payload:
                    raise ValueError("Truncated token data while checking overlap")
                h.update(payload)
                left -= len(payload)
            yield h.digest()


def _eval_hashes(manifest):
    hashes = set()
    for domains in manifest.values():
        for cfg in domains.values():
            for digest in _source_hashes(cfg):
                hashes.add(digest)
                # A 5M-entry hash set is comfortably under the 64 GiB
                # staging allocation; refuse unbounded holdout growth.
                if len(hashes) > 5_000_000:
                    raise ValueError(
                        "Holdout hash limit exceeded; disk-backed index needed"
                    )
    return hashes


def _identity(**source):
    return {
        "tokenizer": TOKENIZER,
        "tokenizer_revision": TOKENIZER_REVISION,
        "vocab_size": VOCAB_SIZE,
        "boundaries": "content-only",
        **source,
    }


def _plan_identity(strata):
    return {
        "stratification": "token-quantum-v3",
        "strata_sha256": _list_sha(
            [
                (
                    s.name,
                    str(s.weight),
                    s.shards,
                    s.min_quantum_tokens,
                    s.calibration,
                    [
                        (c.name, str(c.weight), c.shards, c.min_quantum_tokens)
                        for c in s.children
                    ],
                )
                for s in strata
            ]
        ),
        "shard_count": sum(len(s.shards) for s in strata),
    }


def _eval_sources(manifest):
    return {
        f"{suite}_{domain}": cfg
        for suite, domains in manifest.items()
        for domain, cfg in domains.items()
    }


def _existing_manifest(output_dir, suite):
    """Check a previously published manifest against its committed payloads."""
    from marin_moe.mixture import MARIN_WEIGHTS, verify_manifest_shares

    path = output_dir / MANIFESTS[suite]
    if not path.is_file():
        return None, {}
    manifest = json.loads(path.read_text())
    if suite == "eval":
        expected = {
            "paloma": set(PALOMA_CONFIGS),
            "uncheatable": set(UNCHEATABLE_DOMAINS),
        }
        if set(manifest) != set(expected) or any(
            set(manifest[suite]) != domains for suite, domains in expected.items()
        ):
            raise ValueError("Existing eval manifest lacks required domains")
        configs = _eval_sources(manifest)
    else:
        if (
            manifest.get("format_version") != 3
            or manifest.get("weights") != MARIN_WEIGHTS
            or set(manifest["sources"]) != set(MARIN_WEIGHTS)
        ):
            raise ValueError(
                "Existing training manifest has the wrong format or mixture"
            )
        configs = manifest["sources"]

    infos = {}
    for name, config in configs.items():
        tokens, offsets, meta = _paths(output_dir, name)
        resolved = {k: str((output_dir / p).resolve()) for k, p in config.items()}
        if resolved != _config(tokens, offsets):
            raise ValueError(f"Unexpected staged payload path for {name}")
        info = json.loads(meta.read_text())
        identity = info["identity"]
        if any(identity.get(k) != v for k, v in _identity().items()):
            raise ValueError(f"Incompatible tokenizer for {name}")
        if suite == "eval":
            if name.startswith("paloma_"):
                domain = name.removeprefix("paloma_")
                expected_identity = _paloma_identity(PALOMA_CONFIGS[domain])
            else:
                domain = name.removeprefix("uncheatable_")
                expected_identity = _uncheatable_identity(domain)
            if identity != expected_identity:
                raise ValueError(f"Wrong eval pin for {name}")
        if (
            validate_source(
                output_dir,
                name,
                identity,
                info["target_tokens"],
                min_docs=info["min_docs"],
            )
            != resolved
        ):
            raise ValueError(f"Corrupt or incomplete {name}; restage {suite}")
        config.update(resolved)
        infos[name] = info
    if suite == "train":
        verify_manifest_shares(
            MARIN_WEIGHTS, {k: v["tokens"] for k, v in infos.items()}
        )
    return manifest, infos


def _paloma_identity(config):
    return _identity(
        dataset=PALOMA,
        revision=PALOMA_REVISION,
        config=config,
        split="val",
        text_field="text",
        shard_order="canonical-sorted-v2",
    )


def _uncheatable_identity(domain):
    return _identity(dataset=UNCHEATABLE, revision=UNCHEATABLE_REVISION, domain=domain)


def _publish(output_dir, suite, manifest):
    configs = _eval_sources(manifest) if suite == "eval" else manifest["sources"]
    for cfg in configs.values():
        cfg.update({k: Path(path).name for k, path in cfg.items()})
    _atomic_json(output_dir / MANIFESTS[suite], manifest)


def _stage_levanter(args, encoder, token):
    """Publish separate, boundary-inclusive datasets without touching training."""
    from marin_moe.data import LEVANTER_FORMAT

    output = args.output_dir
    manifest = output / "levanter_manifest.json"
    manifest.unlink(missing_ok=True)
    _fsync_dir(output)
    suites = {"paloma": {}, "uncheatable": {}}

    def stage(suite, domain, docs, identity):
        name = f"levanter_{suite}_{domain}"
        identity.update(boundaries=LEVANTER_FORMAT, eval_domain=f"{suite}/{domain}")
        cfg = write_source(
            output, name, docs, encoder, identity, resume=args.resume, levanter=True
        )
        suites[suite][domain] = {key: Path(p).name for key, p in cfg.items()}
        info = json.loads(_paths(output, name)[2].read_text())
        print(
            f"{name}: {info['tokens']:,} tokens / {info['documents']:,} docs",
            flush=True,
        )

    for domain, config in PALOMA_CONFIGS.items():
        docs = iter_hf_documents(
            PALOMA,
            PALOMA_REVISION,
            cache_dir=args.cache_dir,
            token=token,
            config=config,
            split="val",
        )
        stage("paloma", domain, docs, _paloma_identity(config))
    for domain in UNCHEATABLE_DOMAINS:
        docs = iter_uncheatable_documents(domain, args.cache_dir, strict=True)
        stage("uncheatable", domain, docs, _uncheatable_identity(domain))
    # Match the recipe's validation order, including its non-alphabetical
    # Uncheatable subsets, when taking the FP32 domain mean.
    _atomic_json(
        manifest, {"format": LEVANTER_FORMAT, "suites": suites}, sort_keys=False
    )


def _stage(args, encoder, token):
    from marin_moe.mixture import MARIN_WEIGHTS, verify_manifest_shares

    out = args.output_dir
    selected = set(MANIFESTS) if args.suites == "all" else {args.suites}
    manifests, infos = {}, {}
    for suite, filename in MANIFESTS.items():
        if suite in selected:
            # Existing payloads can be replaced. Unpublish this manifest first.
            (out / filename).unlink(missing_ok=True)
        else:
            manifest, sources = _existing_manifest(out, suite)
            if manifest is not None:
                manifests[suite] = manifest
                infos.update(sources)
    (out / "staging_summary.json").unlink(missing_ok=True)
    _fsync_dir(out)

    def stage(name, documents, identity, target=None, **options):
        config = write_source(
            out, name, documents, encoder, identity, target, args.resume, **options
        )
        info = infos[name] = json.loads(_paths(out, name)[2].read_text())
        print(
            f"{name}: {info['tokens']:,} tokens / {info['documents']:,} docs",
            flush=True,
        )
        return config

    if "eval" in selected:
        paloma, uncheatable = {}, {}
        for domain, config in PALOMA_CONFIGS.items():
            docs = iter_hf_documents(
                PALOMA,
                PALOMA_REVISION,
                cache_dir=args.cache_dir,
                token=token,
                config=config,
                split="val",
            )
            paloma[domain] = stage("paloma_" + domain, docs, _paloma_identity(config))
        for domain in UNCHEATABLE_DOMAINS:
            uncheatable[domain] = stage(
                "uncheatable_" + domain,
                iter_uncheatable_documents(domain, args.cache_dir),
                _uncheatable_identity(domain),
            )
        manifests["eval"] = {"paloma": paloma, "uncheatable": uncheatable}

    hashes = eval_sha = None
    if "eval" in manifests:
        hashes = _eval_hashes(manifests["eval"])
        eval_sha = hashlib.sha256()
        for digest in sorted(hashes):
            eval_sha.update(digest)
        eval_sha = eval_sha.hexdigest()
        if "train" in manifests:
            for name, config in manifests["train"]["sources"].items():
                if infos[name]["identity"].get("eval_sha256") != eval_sha and any(
                    digest in hashes for digest in _source_hashes(config)
                ):
                    raise ValueError(f"{name} overlaps eval; restage with --suites all")
    if "eval" in selected:
        _publish(out, "eval", manifests["eval"])

    if "train" in selected:
        paths = fetch_cc_paths(args.cache_dir)
        index_sha = _list_sha(sorted(set(paths)))
        pilots = PilotCache(args.cache_dir)
        encoder_lock = Lock()

        def cc_encoder(batches):
            with encoder_lock:
                yield from encoder(batches)

        def cc_pilot(path):
            url = _cc_url(path)
            return pilots.get(
                url, "text", lambda: pilot_stream(url, path, "text", cc_encoder)
            )

        def prefetch_cc(paths):
            missing = [
                p
                for p in dict.fromkeys(paths)
                if not pilots.contains(_cc_url(p), "text")
            ]
            if missing:
                with ThreadPoolExecutor(max_workers=16) as pool:
                    list(pool.map(cc_pilot, missing))

        targets = allocate_targets(MARIN_WEIGHTS, args.train_tokens)
        sources = {}
        for name in MARIN_WEIGHTS:
            if name in CC_MARKERS:
                strata = cc_strata(paths, name, SEED, cc_pilot, prefetch=prefetch_cc)
                identity = _identity(
                    dataset=CC_INDEX,
                    revision=index_sha,
                    bucket=name,
                    branch="A",
                    partition="cc_ab_v2"
                    if name in ("hq_actual", "hq_synth")
                    else "all",
                    seed=SEED,
                    eval_sha256=eval_sha,
                    **_plan_identity(strata),
                )

                def reader(path):
                    return iter_cc_documents([path])

                scheme = "nemotron_kind2_ccdump_v3"
            else:
                if name == "starcoder":
                    dataset, revision, field = STARCODER, STARCODER_REVISION, "content"
                else:
                    dataset, revision, field = PROOFPILE, PROOFPILE_REVISION, "text"
                files = _hf_shards(
                    dataset, revision, None, "train", token, metadata=True
                )

                def pilot(path):
                    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{quote(path, safe='/')}"
                    return pilots.get(
                        url,
                        field,
                        lambda: pilot_hf(
                            dataset, revision, path, files[path], field, token, encoder
                        ),
                    )

                if name == "starcoder":
                    strata = starcoder_strata(files, SEED, pilot)
                    scheme = "starcoder_language_tokens_v3"
                else:
                    strata = proofpile_strata(files, SEED, pilot)
                    scheme = "proofpile_corpus_language_tokens_v3"
                identity = _identity(
                    dataset=dataset,
                    revision=revision,
                    split="train",
                    config=None,
                    text_field=field,
                    seed=SEED,
                    partition="A" if name == "starcoder" else None,
                    eval_sha256=eval_sha,
                    **_plan_identity(strata),
                )

                def reader(path):
                    return iter_hf_documents(
                        dataset,
                        revision,
                        cache_dir=args.cache_dir,
                        token=token,
                        text_field=field,
                        files=[path],
                    )

            sources[name] = stage(
                name,
                None,
                identity,
                targets[name],
                min_docs=8,
                exclude_hashes=hashes,
                strata=strata,
                open_shard_docs=reader,
                diversity_scheme=scheme,
            )
        verify_manifest_shares(
            MARIN_WEIGHTS, {name: infos[name]["tokens"] for name in sources}
        )
        manifests["train"] = {
            "format_version": 3,
            "weights": MARIN_WEIGHTS,
            "sources": sources,
        }
        _publish(out, "train", manifests["train"])

    summary = {
        "tokenizer": TOKENIZER,
        "tokenizer_revision": TOKENIZER_REVISION,
        "vocab_size": VOCAB_SIZE,
        "seed": SEED,
        "literal_special_tokens": "encoded as ordinary text",
        "train_eval_overlap": "exact tokenized documents checked"
        if hashes is not None and "train" in manifests
        else "unchecked",
        "sources": infos,
        "manifests": {suite: MANIFESTS[suite] for suite in manifests},
        "totals": {
            key: sum(info[key] for info in infos.values())
            for key in ("tokens", "documents", "token_bytes", "offset_bytes")
        },
    }
    _atomic_json(out / "staging_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--suites",
        choices=("all", "train", "eval", "levanter"),
        default="all",
        help="'all' stages training and native eval. 'levanter' separately stages levanter_manifest.json.",
    )
    parser.add_argument("--train-tokens", type=int, default=DEFAULT_TRAIN_TOKENS)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument(
        "--resume", action="store_true", help="reuse verified source payloads"
    )
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.cache_dir = args.cache_dir.expanduser().resolve()
    if args.suites in ("all", "train"):
        from marin_moe.mixture import MARIN_WEIGHTS, verify_manifest_shares

        # Reject impossible mixtures before downloading or unpublishing anything.
        try:
            quotas = allocate_targets(MARIN_WEIGHTS, args.train_tokens)
            verify_manifest_shares(MARIN_WEIGHTS, quotas)
        except ValueError as exc:
            parser.error(f"{exc}. Increase --train-tokens to preserve the mixture.")
    if args.workers < 1:
        parser.error("Positive number of workers required")
    if args.output_dir.is_relative_to(args.cache_dir) or args.cache_dir.is_relative_to(
        args.output_dir
    ):
        parser.error("Output and cache directories must be disjoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import get_token

    token = get_token()
    try:
        with (args.output_dir / ".stage.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another stager owns the output directory") from None
            tokenizer_file = download_tokenizer(args.cache_dir, token)
            levanter = args.suites == "levanter"
            with BatchEncoder(
                tokenizer_file, args.workers, levanter=levanter
            ) as encoder:
                if levanter:
                    _stage_levanter(args, encoder, token)
                else:
                    _stage(args, encoder, token)
    except Exception as error:
        message = str(error)
        if token:
            message = message.replace(token, "[REDACTED]")
        parser.exit(1, f"Staging failed: {message}\n")


if __name__ == "__main__":
    main()
