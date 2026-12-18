"""Deterministic document-addressable packing and mixture manifests.

Training and native eval store content only and insert explicit boundaries.
The separate Levanter eval format includes boundaries in the token stream.
"""

import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .mixture import MARIN_WEIGHTS, verify_manifest_shares, verify_source_diversity
from .norms import derive_seed, seed_digest
from .packing import TokenMetadata

TOKENIZER = "NousResearch/Meta-Llama-3.1-8B"
TOKENIZER_REVISION = "1f47e50cdbe8"
VOCAB_SIZE = 128256
LEVANTER_FORMAT = "marin-levanter-v1"


class LocalDocuments:
    """Memory-mapped flat token arrays with explicit document offsets."""

    def __init__(self, path, offsets, *, strict_offsets=False):
        p = Path(path)
        self.identity = (
            str(p.resolve()),
            str(Path(offsets).resolve()),
            p.stat().st_size,
            p.stat().st_mtime_ns,
            Path(offsets).stat().st_size,
            Path(offsets).stat().st_mtime_ns,
        )
        self.tokens = (
            np.load(p, mmap_mode="r", allow_pickle=False)
            if p.suffix == ".npy"
            else np.memmap(p, dtype="<i4", mode="r")
        )
        self.offsets = np.load(offsets, mmap_mode="r", allow_pickle=False)
        if self.tokens.ndim != 1 or not _valid_offsets(
            self.offsets, len(self.tokens), strict=strict_offsets
        ):
            raise ValueError("Invalid token array or document offsets")

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.tokens[self.offsets[i] : self.offsets[i + 1]].tolist()


def _valid_offsets(offsets, tokens, *, strict):
    if (
        offsets.ndim != 1
        or offsets.dtype.kind not in "iu"
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != tokens
    ):
        return False
    compare = np.greater if strict else np.greater_equal
    for start in range(0, len(offsets) - 1, 1_000_000):
        chunk = offsets[start : start + 1_000_001]
        if not compare(chunk[1:], chunk[:-1]).all():
            return False
    return True


def _source(config, base):
    source = LocalDocuments(
        base / Path(config["path"]).expanduser(),
        base / Path(config["offsets"]).expanduser(),
        strict_offsets=True,
    )
    if source.tokens.dtype != np.dtype("<i4"):
        raise ValueError("Staged content token IDs must be little-endian int32")
    return source


def load_manifest(path):
    """Load and validate the staged nine-source training mixture."""
    path = Path(path).expanduser().resolve()
    spec = json.loads(path.read_text())
    weights = spec["weights"]
    if spec.get("format_version") != 3:
        raise ValueError("Training requires a pretokenized format v3 manifest")
    if weights != MARIN_WEIGHTS or set(spec["sources"]) != set(weights):
        raise ValueError("Training requires the locked nine-source Marin weights")
    sources = {}
    for name, cfg in spec["sources"].items():
        try:
            source = _source(cfg, path.parent)
            meta_path = Path(source.identity[0]).with_suffix(".meta.json")
            info = json.loads(meta_path.read_text())
            identity = info["identity"]
            if (
                info.get("format_version") != 3
                or identity.get("tokenizer") != TOKENIZER
                or identity.get("tokenizer_revision") != TOKENIZER_REVISION
                or identity.get("vocab_size") != VOCAB_SIZE
                or identity.get("boundaries") != "content-only"
            ):
                raise ValueError("Incompatible tokenizer or staging format")
            verify_source_diversity(name, info)
            if (
                len(source.tokens) != info["tokens"]
                or len(source) != info["documents"]
                or info["token_bytes"] != source.identity[2]
                or info["offset_bytes"] != source.identity[4]
            ):
                raise ValueError("Sidecar counts or byte sizes do not match payloads")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid staged training source {name}: {exc}") from exc
        sources[name] = source
    verify_manifest_shares(
        weights, {name: len(s.tokens) for name, s in sources.items()}
    )
    return sources, weights


@dataclass
class PackedBatch:
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    metadata: TokenMetadata
    levanter_equiv_tokens: int | None = None

    def pin_memory(self):
        m = self.metadata
        return PackedBatch(
            self.input_ids.pin_memory(),
            self.target_ids.pin_memory(),
            TokenMetadata(*(x.pin_memory() for x in (m.is_valid, m.is_bos, m.is_eos))),
            self.levanter_equiv_tokens,
        )

    def to(self, device, *, non_blocking=False):
        m = self.metadata
        return PackedBatch(
            self.input_ids.to(device, non_blocking=non_blocking),
            self.target_ids.to(device, non_blocking=non_blocking),
            TokenMetadata(
                *(
                    x.to(device, non_blocking=non_blocking)
                    for x in (m.is_valid, m.is_bos, m.is_eos)
                )
            ),
            self.levanter_equiv_tokens,
        )


def _feistel_keys(*parts: str | int) -> tuple[int, int, int, int]:
    return struct.unpack("<4Q", seed_digest(*parts))


def feistel_permute(index: int, n: int, keys: tuple[int, int, int, int]) -> int:
    """O(1) space, four alternating Feistel rounds with cycle walking."""
    if not 0 <= index < n:
        raise ValueError("Document index out of range")
    if n == 1:
        return 0
    bits = (n - 1).bit_length()
    lo_bits = bits // 2
    lo_mask, hi_mask = (1 << lo_bits) - 1, (1 << (bits - lo_bits)) - 1
    x = index
    while True:
        lo, hi = x & lo_mask, (x >> lo_bits) & hi_mask
        for r, key in enumerate(keys):
            rhs = hi if r % 2 == 0 else lo
            z = (
                (rhs * 0xBF58476D1CE4E5B9 + key) ^ ((rhs >> 17) * 0x94D049BB133111EB)
            ) & 0xFFFFFFFFFFFFFFFF
            f = z ^ (z >> 31)
            if r % 2 == 0:
                lo = (lo ^ f) & lo_mask
            else:
                hi = (hi ^ f) & hi_mask
        x = (hi << lo_bits) | lo
        if x < n:
            return x


def load_levanter_tokenizer(path):
    """Pin both the BPE merges and the special-token definitions for training."""
    from tokenizers import Tokenizer

    raw = Path(path).expanduser().read_bytes()
    if hashlib.sha256(raw).hexdigest() != (
        "76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa"
    ):
        raise ValueError(
            f"Expected tokenizer.json from {TOKENIZER}@{TOKENIZER_REVISION}"
        )
    tokenizer = Tokenizer.from_str(raw.decode())
    tokenizer.encode_special_tokens = False  # Recognize literal special tokens.
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def _packed_rows(inputs, eos, *, next_tokens=None, count=None):
    """Build predictions and attention segments from complete rows.

    Levanter scores every in-row pair. Native training supplies the next
    token after each row cut and excludes predictions made from EOS.
    """
    targets = torch.full_like(inputs, -100)
    targets[:, :-1] = inputs[:, 1:]
    if next_tokens is not None:
        targets[:, -1] = next_tokens
        targets.masked_fill_(eos, -100)

    # Every row starts fresh. An EOS belongs to the document it ends.
    starts = torch.ones_like(eos)
    starts[:, 1:] = eos[:, :-1]
    valid = torch.ones_like(eos)
    if count is not None:  # Levanter eval may pad the final batch with whole rows.
        valid[count:] = False
        targets[count:] = -100
        starts[count:] = False
        eos[count:] = False
    return PackedBatch(inputs, targets, TokenMetadata(valid, starts, eos))


class PackedDocumentStream:
    """Token-weighted mix with per-source cursors and deterministic resume.

    All docs may span row boundaries, resetting metadata at each continuation
    (without inserting extra BOS tokens). By default, predict across a row cut
    but never past a document end. levanter_targets reverses those two choices
    without changing the input stream or attention. A pinned levanter_tokenizer
    also retokenizes each document with Marin's space before EOS. It changes
    row cuts. Per-source positions and offsets identify the next unread token.
    Data shards must have consistent non-overlapping rank assignments.
    """

    def __init__(
        self,
        sources,
        weights=None,
        *,
        seq_len=4096,
        bos_id=128000,
        eos_id=128001,
        pad_id=0,
        rank=0,
        world_size=1,
        seed=0,
        stream_tag: str = "branch_a",
        global_bs: int | None = None,
        levanter_targets: bool = False,
        levanter_tokenizer=None,
    ):
        if seq_len < 2 or not 0 <= rank < world_size or not sources:
            raise ValueError("Invalid packing geometry")
        if global_bs is not None and (global_bs <= 0 or global_bs % world_size):
            raise ValueError("Global batch must be divisible by world size")
        self.sources = sources
        self.weights = weights or dict.fromkeys(sources, 1.0)
        if set(self.weights) != set(sources) or any(
            w <= 0 for w in self.weights.values()
        ):
            raise ValueError("Empty source or bad mixture")
        n_lanes = world_size if global_bs is None else global_bs
        for name, source in sources.items():
            if len(source) < n_lanes:
                raise ValueError(
                    f"Source {name!r} has {len(source)} documents; "
                    f"requires at least {n_lanes} documents for disjoint packing lanes"
                )
        self.seq_len, self.bos_id, self.eos_id, self.pad_id = (
            seq_len,
            bos_id,
            eos_id,
            pad_id,
        )
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.stream_tag, self.global_bs = stream_tag, global_bs
        if levanter_tokenizer is not None and (bos_id, eos_id) != (128000, 128001):
            raise ValueError("Levanter tokenization requires Llama-3 boundaries")
        self.levanter_tokenizer = levanter_tokenizer
        self.levanter_targets = levanter_targets or levanter_tokenizer is not None
        self._keys = {}
        self.positions = dict.fromkeys(sources, 0)
        self.tokens = dict.fromkeys(sources, 0)
        self.offsets = dict.fromkeys(sources, 0)
        self._documents = {}

        # Key document order by global row so it is independent of rank count.
        self._lanes = None
        if global_bs is not None:
            rows_per_rank = global_bs // world_size
            start = rank * rows_per_rank
            self._lanes = []
            for row in range(start, start + rows_per_rank):
                lane = PackedDocumentStream(
                    sources,
                    self.weights,
                    seq_len=seq_len,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    rank=row,
                    world_size=global_bs,
                    seed=seed,
                    stream_tag=stream_tag,
                    levanter_targets=levanter_targets,
                    levanter_tokenizer=levanter_tokenizer,
                )
                # Stagger the mixture so rows don't all start with the same source.
                for name, weight in self.weights.items():
                    phase = (
                        derive_seed("mix_phase", stream_tag, seed, name) + row
                    ) % global_bs
                    lane.tokens[name] = weight * seq_len * (phase / global_bs)
                self._lanes.append(lane)

    def state_dict(self):
        return {
            "positions": self.positions.copy(),
            "offsets": self.offsets.copy(),
            "sources": {
                name: (getattr(source, "identity", None), len(source))
                for name, source in self.sources.items()
            },
            "weights": self.weights.copy(),
            "geometry": (self.seq_len, self.bos_id, self.eos_id, self.pad_id),
            "tokens": self.tokens.copy(),
            "rank": self.rank,
            "world_size": self.world_size,
            "seed": self.seed,
            "stream_tag": self.stream_tag,
            "global_bs": self.global_bs,
            "lanes": [lane.state_dict() for lane in self._lanes]
            if self._lanes is not None
            else None,
            "ordering_version": 3,
            "levanter_targets": self.levanter_targets,
            "levanter_tokenization": self.levanter_tokenizer is not None,
        }

    def load_state_dict(self, state):
        if state.get("levanter_tokenization", False) != (
            self.levanter_tokenizer is not None
        ):
            raise ValueError("Training tokenization changed on exact resume")
        if state.get("levanter_targets", False) != self.levanter_targets:
            raise ValueError("Training targets changed on exact resume")
        current = self.state_dict()
        if any(
            state.get(k) != current[k]
            for k in (
                "sources",
                "weights",
                "geometry",
                "rank",
                "world_size",
                "seed",
                "stream_tag",
                "global_bs",
                "ordering_version",
            )
        ) or set(state["positions"]) != set(self.sources):
            raise ValueError("Data topology or mixture changed on exact resume")
        if self._lanes is not None:
            if len(state["lanes"]) != len(self._lanes):
                raise ValueError("Data lane count changed")
            for lane, saved in zip(self._lanes, state["lanes"]):
                lane.load_state_dict(saved)
        self.positions, self.tokens = state["positions"].copy(), state["tokens"].copy()
        self._documents.clear()
        self.offsets = state.get("offsets", dict.fromkeys(self.sources, 0)).copy()

    def _peek(self, name):
        cached = self._documents.get(name)
        if cached is not None and cached[0] == self.positions[name]:
            return cached[1]
        source = self.sources[name]
        m = len(source)
        n = (m - 1 - self.rank) // self.world_size + 1
        epoch, i = divmod(self.positions[name], n)
        # Cache only the current epoch per source (bounded memory).
        cached = self._keys.get(name)
        if cached is None or cached[0] != epoch:
            cached = (
                epoch,
                _feistel_keys(
                    "packed_doc_stream", self.stream_tag, self.seed, name, epoch
                ),
            )
            self._keys[name] = cached
        slot = self.rank + i * self.world_size
        document = source[feistel_permute(slot, m, cached[1])]
        if self.levanter_tokenizer is None:
            doc = [self.bos_id, *map(int, document), self.eos_id]
        else:
            # Decode the complete, untruncated v3 document. Appending ID 220
            # would miss whitespace merges and literal special tokens.
            tok = self.levanter_tokenizer
            text = tok.decode(document, skip_special_tokens=False)
            encoded = tok.encode(text + " <|end_of_text|>", add_special_tokens=False)
            doc = [self.bos_id, *encoded.ids]
        self._documents[name] = (self.positions[name], doc)
        return doc

    def _row(self):
        x, ends = [], []
        while len(x) < self.seq_len:
            # Finish a split document at column zero before sampling another
            # source. Its partial row was already charged to the mixture debt.
            pending = next((k for k, offset in self.offsets.items() if offset), None)
            name = (
                pending
                if pending is not None
                else min(
                    self.sources, key=lambda k: (self.tokens[k] / self.weights[k], k)
                )
            )
            doc = self._peek(name)
            offset = self.offsets[name]
            remaining = self.seq_len - len(x)
            end = min(len(doc), offset + remaining)
            chunk = doc[offset:end]
            full = end == len(doc)
            x.extend(chunk)
            if full:
                ends.append(len(x) - 1)
            self.tokens[name] += len(chunk)
            self.offsets[name] = 0 if full else end
            self.positions[name] += int(full)
            if not full:
                break
        return x, ends, -100 if full else doc[end]

    def batch(self, batch_size):
        if batch_size <= 0:
            raise ValueError("Positive batch size required")
        if self._lanes is not None:
            if batch_size != len(self._lanes):
                raise ValueError("Batch size must equal the owned virtual lane count")
            rows = [lane._row() for lane in self._lanes]
        else:
            rows = [self._row() for _ in range(batch_size)]
        tokens, ends, following = zip(*rows)
        inputs = torch.tensor(tokens)
        if self.levanter_tokenizer is not None:
            # Literal EOS inside the text also resets attention.
            eos = inputs == self.eos_id
        else:
            # Custom content IDs can equal a marker without ending a document.
            eos = torch.zeros_like(inputs, dtype=torch.bool)
            for row, indices in enumerate(ends):
                eos[row, indices] = True
        next_tokens = None if self.levanter_targets else torch.tensor(following)
        return _packed_rows(inputs, eos, next_tokens=next_tokens)


def evaluation_batches(
    source,
    *,
    seq_len=4096,
    batch_size=8,
    bos_id=128000,
    eos_id=128001,
    pad_id=0,
    rank=0,
    world_size=1,
):
    """Finite held-out stream; each pinned document scored exactly once.

    All ranks emit identical batch counts; empty rank positions are explicitly
    masked. Oversized documents use non-overlapping input windows and shifted
    targets extending one token beyond each window when available; no target
    is omitted or scored twice.
    """
    if batch_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("Invalid eval shard")
    if seq_len < 2:
        raise ValueError("Evaluation windows require at least two tokens")

    def windows():
        for i in range(len(source)):
            doc = [bos_id, *map(int, source[i]), eos_id]
            for start in range(0, len(doc) - 1, seq_len):
                end = min(start + seq_len, len(doc))
                yield doc[start:end], doc[start + 1 : end + 1], end == len(doc)

    iterator = iter(windows())
    step = world_size * batch_size
    while chunk := list(islice(iterator, step)):
        inputs, targets, metadata = [], [], []
        chunk = chunk + [([], [], False)] * (step - len(chunk))
        for doc, target, complete in chunk[rank * batch_size : (rank + 1) * batch_size]:
            m = TokenMetadata.from_cu_seqlens(
                torch.tensor([0, len(doc)] if doc else [0]), seq_len, complete
            )
            inputs.append(torch.tensor(doc + [pad_id] * (seq_len - len(doc))))
            targets.append(torch.tensor(target + [-100] * (seq_len - len(target))))
            metadata.append(m)
        yield PackedBatch(
            torch.stack(inputs),
            torch.stack(targets),
            TokenMetadata(
                *(
                    torch.stack([getattr(m, k) for m in metadata])
                    for k in ("is_valid", "is_bos", "is_eos")
                )
            ),
        )


def trailing_whitespace_token_ids(tokenizer) -> frozenset[int]:
    """Identify whitespace-ending tokens that merge with an appended space.

    Decode the vocabulary once, not each held-out document. Use the backend
    tokenizer when available to avoid HF text-cleanup changing the suffix.
    """
    tokenizer = getattr(tokenizer, "backend_tokenizer", tokenizer)
    merged = set()
    for token_id in tokenizer.get_vocab().values():
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if text.endswith((" ", "\t")):
            encoding = tokenizer.encode(text + " ", add_special_tokens=False)
            if len(getattr(encoding, "ids", encoding)) == 1:
                merged.add(token_id)
    return frozenset(merged)


# Generated by trailing_whitespace_token_ids on TOKENIZER_REVISION
# (tokenizer.json git blob f916e71031fa). Keep scoring independent of HF caches.
# fmt: off
LLAMA_SPACE_MERGES = frozenset({
    197, 220, 256, 257, 260, 262, 286, 298, 310, 338, 394,
    415, 465, 504, 573, 667, 692, 792, 996, 1014, 1078, 1164,
    1408, 1696, 1733, 1835, 1881, 1961, 2236, 2342, 2611, 2623, 2750,
    2829, 3425, 3586, 3762, 3909, 4391, 4672, 4700, 5218, 5291, 5351,
    5516, 6096, 6508, 6585, 6663, 6794, 7163, 7603, 7624, 7714, 7938,
    8004, 8299, 8497, 8860, 9281, 9543, 9898, 10724, 10812, 11317, 12049,
    12133, 12216, 13137, 13362, 13771, 13854, 14600, 14984, 15628, 15791, 17107,
    17712, 18115, 18492, 18830, 18952, 19273, 19756, 19827, 19829, 20913, 21502,
    21649, 22219, 22232, 23136, 24144, 24311, 25153, 25343, 26857, 27157, 27821,
    29766, 29902, 31116, 31463, 31517, 32144, 32770, 33079, 33778, 33817, 33914,
    37621, 38183, 38244, 39271, 39558, 39584, 40584, 41204, 42156, 43082, 43808,
    44311, 47245, 47564, 47700, 47871, 48223, 48649, 49992, 52168, 52193, 56899,
    58754, 59347, 59691, 66326, 66596, 67626, 70073, 75012, 77466, 82321, 96905,
    98517,
})
# fmt: on


def marin_eval_batches(
    source,
    *,
    seq_len=4096,
    batch_size=8,
    bos_id=128000,
    eos_id=128001,
    pad_id=0,
    rank=0,
    world_size=1,
    max_examples=4096,
    trailing_ws_token_ids: frozenset[int] | None = None,
):
    """Opt-in Levanter-equivalent flat-chunk denominator.

    Keep document-masked attention and exclude untrained EOS input logits.
    Each EOS with a next token in the same chunk contributes two virtual
    denominator tokens (the split space and zero-loss EOS -> BOS transition),
    or just the transition if the document's last token ends in ASCII space
    or tab and the appended space re-encodes with it as a single token.
    This is an approximation to Levanter tokenization, not the primary metric.
    """
    if seq_len < 2 or batch_size <= 0 or not 0 <= rank < world_size or max_examples < 0:
        raise ValueError("Invalid Marin eval geometry")
    if trailing_ws_token_ids is None:
        tokenizer = getattr(source, "tokenizer", None)
        trailing_ws_token_ids = (
            trailing_whitespace_token_ids(tokenizer)
            if tokenizer is not None
            else frozenset()
        )

    def rows():
        # Stream the canonical flat token order without materializing the
        # entire domain. Boundary flags come from explicit inserted markers.
        x, eos, bos, extra_space = [], [], [], []
        for i in range(len(source)):
            doc = [bos_id, *map(int, source[i]), eos_id]
            # Only content tokens can merge. Keep this document-level flag
            # when the EOS falls in a continuation (even at column zero).
            merged = len(doc) > 2 and doc[-2] in trailing_ws_token_ids
            offset = 0
            while offset < len(doc):
                end = min(len(doc), offset + seq_len - len(x))
                count = end - offset
                full = end == len(doc)
                x.extend(doc[offset:end])
                bos.extend([True] + [False] * (count - 1))
                eos.extend([False] * (count - 1) + [full])
                extra_space.extend([False] * (count - 1) + [full and not merged])
                offset = end
                if len(x) == seq_len:
                    targets = [
                        -100 if eos[j] else x[j + 1] for j in range(seq_len - 1)
                    ] + [-100]
                    # EOS->BOS is already included in seq_len-1. Add a second
                    # virtual denominator token only on non-merged boundaries.
                    denom = seq_len - 1 + sum(extra_space[:-1])
                    yield (
                        torch.tensor(x),
                        torch.tensor(targets),
                        TokenMetadata(
                            *(
                                torch.tensor(v, dtype=torch.bool)
                                for v in ([True] * seq_len, bos, eos)
                            )
                        ),
                        denom,
                    )
                    x, eos, bos, extra_space = [], [], [], []
        # As in Levanter, leave the incomplete flat tail unscored.

    iterator = islice(rows(), max_examples)
    step = world_size * batch_size
    dummy = (
        torch.full((seq_len,), pad_id, dtype=torch.long),
        torch.full((seq_len,), -100, dtype=torch.long),
        TokenMetadata(*(torch.zeros(seq_len, dtype=torch.bool) for _ in range(3))),
        0,
    )
    while chunk := list(islice(iterator, step)):
        chunk += [dummy] * (step - len(chunk))
        local = chunk[rank * batch_size : (rank + 1) * batch_size]
        yield PackedBatch(
            torch.stack([r[0] for r in local]),
            torch.stack([r[1] for r in local]),
            TokenMetadata(
                *(
                    torch.stack([getattr(r[2], k) for r in local])
                    for k in ("is_valid", "is_bos", "is_eos")
                )
            ),
            sum(r[3] for r in local),
        )


def levanter_eval_batches(
    source,
    *,
    seq_len=4096,
    batch_size=8,
    bos_id=128000,
    eos_id=128001,
    pad_id=0,
    rank=0,
    world_size=1,
    max_examples=4096,
):
    """Read Levanter TokenSeqDataset windows from already encoded documents.

    GrugLmExample.causal resets attention *after* any EOS, including literal
    EOS in the text. It scores every next-token pair within a full row,
    including EOS -> BOS. The incomplete final window is discarded.
    """
    if seq_len < 2 or batch_size <= 0 or not 0 <= rank < world_size or max_examples < 0:
        raise ValueError("Invalid Levanter eval geometry")
    tokens = source.tokens
    if not len(tokens):
        return
    if tokens[0] != bos_id or tokens[-1] != eos_id:
        raise ValueError("Expected Levanter documents with matching BOS/EOS IDs")
    rows = min(len(tokens) // seq_len, max_examples)
    for base in range(0, rows, world_size * batch_size):
        first = base + rank * batch_size
        count = max(0, min(batch_size, rows - first))
        x = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
        if count:
            flat = tokens[first * seq_len : (first + count) * seq_len]
            x[:count] = torch.tensor(flat.reshape(count, seq_len))
        yield _packed_rows(x, x == eos_id, count=count)


def load_eval_manifest(path, *, train_sources=None):
    """Load pretokenized, content-only Paloma and Uncheatable domains."""
    return _load_eval_manifest(path, train_sources, levanter=False)


def load_levanter_manifest(path, *, train_sources=None):
    """Load the separate, boundary-inclusive eval artifacts."""
    return _load_eval_manifest(path, train_sources, levanter=True)


def _load_eval_manifest(path, train_sources, *, levanter):
    path = Path(path).expanduser().resolve()
    spec = json.loads(path.read_text())
    if levanter:
        if (
            not isinstance(spec, dict)
            or spec.get("format") != LEVANTER_FORMAT
            or not isinstance(spec.get("suites"), dict)
        ):
            raise ValueError("Expected a Levanter eval manifest (--suites levanter)")
        spec = spec["suites"]
    if set(spec) != {"paloma", "uncheatable"} or not all(spec.values()):
        raise ValueError("Provide separate nonempty Paloma and Uncheatable domains")
    train_paths = {
        source.identity[0]
        for source in (train_sources or {}).values()
        if isinstance(source, LocalDocuments)
    }
    suites = {}
    for suite, domains in spec.items():
        suites[suite] = {}
        for name, cfg in domains.items():
            try:
                source = _source(cfg, path.parent)
                if source.identity[0] in train_paths:
                    raise ValueError("Train/eval source identity overlap")
                # The stager commits each binary payload with a sidecar. A
                # native .npy fixture can also be supplied directly for smoke tests.
                tokens = Path(source.identity[0])
                if levanter or tokens.suffix != ".npy":
                    info = json.loads(tokens.with_suffix(".meta.json").read_text())
                    identity = info["identity"]
                    boundaries = LEVANTER_FORMAT if levanter else "content-only"
                    if (
                        info["format_version"] != 3
                        or identity["boundaries"] != boundaries
                        or identity["tokenizer"] != TOKENIZER
                        or identity["tokenizer_revision"] != TOKENIZER_REVISION
                        or identity["vocab_size"] != VOCAB_SIZE
                        or info["tokens"] != len(source.tokens)
                        or info["documents"] != len(source)
                        or (levanter and identity["eval_domain"] != f"{suite}/{name}")
                    ):
                        mode = "Levanter" if levanter else "native"
                        raise ValueError(f"Incompatible {mode} eval payload")
                    if suite == "paloma":
                        expected = "4chan_meta_sep" if name == "4chan" else name
                        if identity.get("config") != expected:
                            raise ValueError("Wrong Paloma configuration")
                    elif identity.get("domain") != name:
                        raise ValueError("Wrong Uncheatable domain")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise ValueError(
                    f"Invalid staged eval source {suite}/{name}: {exc}"
                ) from exc
            suites[suite][name] = source
    return suites


class BatchPrefetch:
    """One batch ahead; checkpoint the consumed cursor, not the pending one."""

    def __init__(self, stream, batch_size, *, pin=False, device=None):
        self.stream, self.batch_size, self.pin = stream, batch_size, pin
        self.device = torch.device(device) if device is not None else None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.consumed = stream.state_dict()

    def _read(self):
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        batch = self.stream.batch(self.batch_size)
        return (batch.pin_memory() if self.pin else batch), self.stream.state_dict()

    def next(self):
        if self.pending is None:
            self.pending = self.executor.submit(self._read)
        batch, self.consumed = self.pending.result()
        self.pending = self.executor.submit(self._read)
        return batch

    def close(self):
        self.executor.shutdown(wait=True)
        self.stream.load_state_dict(self.consumed)
