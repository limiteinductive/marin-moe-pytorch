"""Marin's nine-source recipe and the share checks used at staging and load time."""

import math

MARIN_WEIGHTS = {
    "hq_actual": 0.91351,
    "hq_synth": 2.72,
    "medium_high": 0.82471,
    "medium": 3.38,
    "medium_low": 1.54,
    "low_actual": 0.70123,
    "low_synth": 0.62771,
    "starcoder": 0.25,
    "proofpile": 0.055,
}
CC_NAMES = {
    "hq_actual",
    "hq_synth",
    "medium_high",
    "medium",
    "medium_low",
    "low_actual",
    "low_synth",
}
SYNTH_NAMES = {
    f"kind=synthetic/kind2={kind}"
    for kind in (
        "diverse_qa_pairs",
        "wrap_medium",
        "extract_knowledge",
        "knowledge_list",
        "distill",
    )
}


def _entropy(shares):
    return -sum(p * math.log(p) for p in shares if p > 0)


def diversity_metadata(
    scheme,
    weights,
    token_counts,
    doc_counts,
    shard_counts,
    shards_available,
    secondary_groups,
    secondary_seen,
    *,
    secondary_weights,
    secondary_counts,
    cell_counts,
    calibration,
):
    """Return the canonical schema; retained raw counters support revalidation."""
    expected = {
        name: float(weight / sum(weights.values())) for name, weight in weights.items()
    }
    total = sum(token_counts.values())
    observed = {name: count / total for name, count in token_counts.items()}
    errors = [abs(observed[k] - expected[k]) for k in expected]
    entropy = _entropy(observed.values())
    expected_secondary = {
        k: float(v / sum(secondary_weights.values()))
        for k, v in secondary_weights.items()
    }
    secondary_counts = {k: secondary_counts.get(k, 0) for k in expected_secondary}
    secondary_total = sum(secondary_counts.values())
    observed_secondary = {
        k: v / secondary_total if secondary_total else 0.0
        for k, v in secondary_counts.items()
    }
    total_volume = sum(cal["upstream_compressed_bytes"] for cal in calibration.values())
    raw_shares = {
        k: cal["upstream_compressed_bytes"] / total_volume
        for k, cal in calibration.items()
    }
    total_estimated = sum(cal["estimated_tokens"] for cal in calibration.values())
    calibrated_shares = {
        k: cal["estimated_tokens"] / total_estimated for k, cal in calibration.items()
    }
    raw_tvd = sum(abs(raw_shares[k] - calibrated_shares[k]) for k in calibration) / 2
    joint_total = sum(secondary_counts.values())
    joint_tvd = 0.0
    joint_weight_total = sum(
        expected[k] for k, cal in calibration.items() if cal.get("children")
    )
    for k, cal in calibration.items():
        if cal.get("children"):
            for group, child in cal["children"].items():
                expected_joint = (
                    expected[k]
                    / joint_weight_total
                    * child["estimated_tokens"]
                    / cal["estimated_tokens"]
                )
                observed_joint = (
                    cell_counts.get(k, {}).get(group, 0) / joint_total
                    if joint_total
                    else 0
                )
                joint_tvd += abs(expected_joint - observed_joint) / 2
    return {
        "scheme": scheme,
        "raw_compressed_byte_shares": raw_shares,
        "raw_compressed_vs_calibrated_tvd": raw_tvd,
        "density_compensation_required": raw_tvd > 0.02,
        "subcorpus_secondary_joint_tvd": joint_tvd,
        "weight_basis": "token_density_calibrated",
        "calibration": calibration,
        "calibrated_tokens_per_byte": {
            k: v["calibrated_tokens_per_byte"] for k, v in calibration.items()
        },
        "compressed_bytes_per_token": {
            k: 1 / v["calibrated_tokens_per_byte"] for k, v in calibration.items()
        },
        "expected_secondary_group_shares": expected_secondary,
        "secondary_group_token_counts": secondary_counts,
        "subcorpus_secondary_token_counts": {
            k: {g: cell_counts.get(k, {}).get(g, 0) for g in cal["children"]}
            for k, cal in calibration.items()
            if cal.get("children")
        },
        "secondary_group_token_shares": observed_secondary,
        "secondary_group_tvd": sum(
            abs(observed_secondary[k] - v) for k, v in expected_secondary.items()
        )
        / 2,
        "expected_subcorpus_shares": expected,
        "subcorpus_token_counts": token_counts,
        "subcorpus_token_shares": observed,
        "subcorpus_doc_counts": doc_counts,
        "subcorpora_total": len(expected),
        "subcorpora_covered": sum(n > 0 for n in token_counts.values()),
        "shards_available": shards_available,
        "shards_touched": len(shard_counts),
        "shard_token_counts": shard_counts,
        "max_shard_token_share": max(shard_counts.values(), default=0) / total,
        "secondary_groups_total": len(secondary_groups),
        "secondary_groups_covered": len(secondary_seen),
        "secondary_groups": sorted(secondary_groups),
        "secondary_groups_seen": sorted(secondary_seen),
        "max_subcorpus_abs_error": max(errors),
        "total_variation_distance": sum(errors) / 2,
        "shannon_entropy_nats": entropy,
        "expected_entropy_nats": _entropy(expected.values()),
        "effective_subcorpora_n_eff": math.exp(entropy),
    }


def verify_manifest_shares(weights, counts):
    if (
        not weights
        or any(
            type(w) not in (float, int) or not math.isfinite(w) or w <= 0
            for w in weights.values()
        )
        or set(weights) != set(counts)
        or any(type(n) is not int or n <= 0 for n in counts.values())
    ):
        raise ValueError("Invalid manifest token counts; restage required")
    total = sum(counts.values())
    total_weight = sum(weights.values())
    if any(abs(counts[k] / total - weights[k] / total_weight) > 0.02 for k in weights):
        raise ValueError("Staged source token shares exceed 2 percentage points")


def verify_source_diversity(name, info):
    """Validate a v3 sidecar against its token counts and calibrated mixture."""

    def require(ok, what):
        if not ok:
            raise ValueError(f"{name}: invalid staged {what}")

    def counts(values, keys, total, *, minimum=0):
        require(
            set(values) == set(keys)
            and all(type(v) is int and v >= minimum for v in values.values())
            and sum(values.values()) == total,
            "token or document counts",
        )

    def agrees(saved, expected):
        if isinstance(expected, dict):
            return (
                isinstance(saved, dict)
                and saved.keys() == expected.keys()
                and all(agrees(saved[k], v) for k, v in expected.items())
            )
        if type(expected) is float:
            return type(saved) in (float, int) and math.isclose(
                saved, expected, rel_tol=1e-6, abs_tol=1e-8
            )
        return type(saved) is type(expected) and saved == expected

    def calibrated_volume(cal):
        volume, sample_bytes, sample_tokens, density, estimate = (
            cal[k]
            for k in (
                "upstream_compressed_bytes",
                "sample_compressed_bytes",
                "sample_tokens",
                "calibrated_tokens_per_byte",
                "estimated_tokens",
            )
        )
        require(
            all(
                type(v) in (int, float) and math.isfinite(v) and v > 0
                for v in (volume, sample_bytes, sample_tokens, density, estimate)
            )
            and agrees(estimate, float(volume * density)),
            "token-density calibration",
        )
        sampled = cal["sampled_shards"]
        require(
            isinstance(sampled, list) and 0 < len(set(sampled)) == len(sampled),
            "pilot shards",
        )
        children = cal.get("children")
        if children:
            for child in children.values():
                calibrated_volume(child)
            for key in (
                "upstream_compressed_bytes",
                "sample_compressed_bytes",
                "sample_tokens",
                "estimated_tokens",
            ):
                require(
                    agrees(cal[key], float(sum(c[key] for c in children.values()))),
                    "parent pilot totals",
                )
        else:
            require(
                len(sampled) <= 2 and agrees(density, sample_tokens / sample_bytes),
                "leaf token density",
            )
        return estimate

    try:
        target, total, docs = (
            info[k] for k in ("target_tokens", "tokens", "documents")
        )
        require(
            type(info["format_version"]) is int
            and info["format_version"] == 3
            and all(type(n) is int for n in (target, total, docs))
            and 1 <= target <= total
            and 1 <= docs <= total,
            "v3 sidecar totals",
        )
        d = info["diversity"]
        cal = d["calibration"]
        weights = {k: calibrated_volume(c) for k, c in cal.items()}
        require(bool(weights), "calibration strata")
        proofpile_weights = {
            "arxiv": 29.0,
            "open-web-math": 14.7,
            "algebraic-stack": 11.0,
        }
        if name == "proofpile":
            require(set(weights) == set(proofpile_weights), "Proof-Pile corpora")
            weights = proofpile_weights
        token_counts = d["subcorpus_token_counts"]
        doc_counts = d["subcorpus_doc_counts"]
        shard_counts = d["shard_token_counts"]
        counts(token_counts, weights, total)
        counts(doc_counts, weights, docs)
        counts(shard_counts, shard_counts, total, minimum=1)
        require(
            all(
                token_counts[k] >= doc_counts[k]
                and bool(token_counts[k]) == bool(doc_counts[k])
                for k in weights
            )
            and type(d["shards_available"]) is int
            and len(shard_counts) <= min(d["shards_available"], docs),
            "stratum and shard counts",
        )
        secondary_weights, secondary_counts = {}, {}
        cells = d["subcorpus_secondary_token_counts"]
        require(
            set(cells) == {k for k, c in cal.items() if c.get("children")},
            "secondary strata",
        )
        if name in CC_NAMES:
            require(set(cells) == set(cal), "Common Crawl dump calibration")
        if name == "proofpile":
            require(
                set(cells) == {"algebraic-stack"},
                "Algebraic Stack language calibration",
            )
        for k in cells:
            children = cal[k]["children"]
            counts(cells[k], children, token_counts[k])
            for group, child in children.items():
                share = (
                    weights[k] * child["estimated_tokens"] / cal[k]["estimated_tokens"]
                )
                secondary_weights[group] = secondary_weights.get(group, 0) + share
                secondary_counts[group] = (
                    secondary_counts.get(group, 0) + cells[k][group]
                )
        scheme = (
            "nemotron_kind2_ccdump_v3"
            if name in CC_NAMES
            else {
                "starcoder": "starcoder_language_tokens_v3",
                "proofpile": "proofpile_corpus_language_tokens_v3",
            }.get(name, d["scheme"])
        )
        expected = diversity_metadata(
            scheme,
            weights,
            token_counts,
            doc_counts,
            shard_counts,
            d["shards_available"],
            set(secondary_weights),
            {k for k, n in secondary_counts.items() if n},
            secondary_weights=secondary_weights,
            secondary_counts=secondary_counts,
            cell_counts=cells,
            calibration=cal,
        )
        require(all(agrees(d[k], v) for k, v in expected.items()), "diversity metrics")
        require(
            d["max_subcorpus_abs_error"] <= 0.02
            and d["total_variation_distance"] <= 0.03
            and d["secondary_group_tvd"] <= 0.03
            and d["subcorpus_secondary_joint_tvd"] <= 0.03,
            "mixture fidelity",
        )
        if total < 2_000_000:
            return
        require(
            all(
                weight < 0.005 or token_counts[k] > 0
                for k, weight in expected["expected_subcorpus_shares"].items()
            ),
            "major strata coverage",
        )
        if name == "starcoder":
            require(
                len(weights) >= 90 and d["subcorpora_covered"] >= 85,
                "StarCoder languages",
            )
        if name == "proofpile":
            require(
                d["subcorpora_covered"] == 3 and d["secondary_groups_covered"] >= 12,
                "Proof-Pile corpus and language coverage",
            )
        if name == "hq_synth":
            require(
                set(weights) == SYNTH_NAMES and d["subcorpora_covered"] == 5,
                "HQ synthetic subkind coverage",
            )
        if total >= 20_000_000 and d["shards_available"] >= 16:
            require(
                len(shard_counts) >= 16 and d["max_shard_token_share"] <= 0.20,
                "shard coverage",
            )
        if name in CC_NAMES and total >= 100_000_000 and len(secondary_weights) >= 50:
            require(d["secondary_groups_covered"] >= 40, "Common Crawl dump coverage")
        if len(weights) >= 3:
            require(
                d["shannon_entropy_nats"] >= 0.95 * d["expected_entropy_nats"],
                "stratum entropy",
            )
    except (
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:
        raise ValueError(f"{name}: malformed v3 staging sidecar") from exc
