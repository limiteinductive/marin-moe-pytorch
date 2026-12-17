"""Check a staged validation set with python -m tests.test_levanter MANIFEST.

Reference: marin-community/marin@923b10e70ca5af3f41ca88112f6de14d50753302,
JAX 0.10.1 CPU, tokenizers 0.22.2. Local inputs were Paloma@65cd6fc59dba
(sorted val/val*.jsonl.gz), Uncheatable@185c463882a8 (September 1–14, 2025),
and Llama-3.1 tokenizer.json git blob f916e71031fa.

Run Marin's tokenize_batches_with_id with the HF backend, write_levanter_cache,
then build_tagged_evaluator with length 4096, batch 512 and max_eval_batches 8.
For each domain, concatenate unpadded rows in loader order. The reference
hashes cover the six arrays below. All use little-endian int32 except the
int64 document offsets, which include zero and the final token count.
"""

import argparse
import hashlib

from marin_moe.data import levanter_eval_batches, load_levanter_manifest


_EXPECTED = {
    "paloma/4chan": "25d0d0d9c48dddc8ca2d8d703b08e98ca6ced4661a9a0bd73fd656a964b7e4d5",
    "paloma/c4_100_domains": "7a3f2f6c1454ae761fc6fc19994fd30f67e4e1c89e5055c7af61ce85c1afbf3d",
    "paloma/c4_en": "1b1bce75a204d4458cf0b37d1278923eb95fafb18d09f195426d33fcb08b0cfc",
    "paloma/dolma-v1_5": "1491cb4905d92db8d9795fdbabb7c2602a22b172b3088ea74ea580acadb9ac78",
    "paloma/dolma_100_programing_languages": "b542f139ac6b6a679d2888025acaad16799c0e2b556e7bc0ca730b5a810655ee",
    "paloma/dolma_100_subreddits": "4ebe24d0a9e21fd07f41741d74f550c087af42139c81474305fb3db6cd30b828",
    "paloma/falcon-refinedweb": "fe64d08677d6f26fa1808df9d26fecd989674cc364d7832cfac4a3eaa75570df",
    "paloma/gab": "f864b35c56bce019c8dbebd39dd19e0d5c94f9cb82bdbce8af245a25680b52fc",
    "paloma/m2d2_s2orc_unsplit": "640cf752005720b4bf1aadd2dfcac5737785f443ba47e88d695226d84c4889af",
    "paloma/m2d2_wikipedia_unsplit": "f0da16efc36961bea9cf8baaf907d86557157c8dcfea43794c8e54dfcc168a74",
    "paloma/manosphere_meta_sep": "991cab70825be2f3eaf266d9b8009422e719e67285783708612bc2fd03b3791c",
    "paloma/mc4": "145fd06eff95649dddc9597d7eb8d704c50ad48302639769452106ca49fc91a5",
    "paloma/ptb": "51b83068c3bdc65bf02b38291ce744f23e178531b88fa5b9b462f912c1b655b2",
    "paloma/redpajama": "a3d5e9fb1b3df1534bd453f67e9a3a0efa96f54dd7573604085092ff432b250f",
    "paloma/twitterAAE_HELM_fixed": "981286e7448e0f5c47d4d5d736b5de849808d5a4f47af938f31a423b99df9aaa",
    "paloma/wikitext_103": "4031dd39d311744a4c92f01ff4939c6248b8016da934f3a4417d9e04f59efad2",
    "uncheatable/ao3_english": "f83753ed56af748d3bc6bf7f289d7967ee019354d4800d4c4d3276a7a29ae995",
    "uncheatable/arxiv_computer_science": "948ef2f4ae367a6cf4c25b5a3cd2c5e6bc5750f58ccbb5ecaf3878c365352771",
    "uncheatable/arxiv_physics": "1ce8a18fe985013dc1eaa860beeb0f263ee9bea83b6c8220b7cbc853c905180a",
    "uncheatable/bbc_news": "c02365d228ea64fcd9791b11cd471fbc23fdce4f7e0d08019288c4fc1636008a",
    "uncheatable/github_cpp": "92f38bfe5bcabab1f09cc3f4e0280902536061ebbd6fb38abc102d1ef0dfb14f",
    "uncheatable/github_python": "e655f055f97d7a42bcfcefdc06b22d3031425e5fb0b2d0b567b675cc9e139b1f",
    "uncheatable/wikipedia_english": "657cf6865b1f35b91cfa7f64fd1fad534984e4feeb417f4c3ebe669fa3385b6f",
}


def _fingerprint(source):
    inputs, segments, weights, targets = (hashlib.sha256() for _ in range(4))
    rows = scored = 0
    for batch in levanter_eval_batches(source):
        m = batch.metadata
        m.check_packing()
        m.check_continuation()
        active = m.is_valid[:, 0]
        if (
            not (m.is_valid == active[:, None]).all()
            or (batch.target_ids[~active] != -100).any()
        ):
            raise ValueError("Expected complete rows and fully masked padding")
        ids = batch.input_ids[active]
        labels = batch.target_ids[active]
        # Upstream has a weight of zero at each row end. Canonicalize its
        # rolled target there to the PyTorch ignore index (-100).
        mask = labels != -100
        inputs.update(ids.numpy().astype("<i4"))
        segments.update((m.is_bos[active].cumsum(1) - 1).numpy().astype("<i4"))
        weights.update(mask.numpy().astype("<i4"))
        targets.update(labels.numpy().astype("<i4"))
        rows += len(ids)
        scored += int(mask.sum())
    raw_ids = hashlib.sha256(source.tokens)
    offsets = hashlib.sha256(source.offsets.astype("<i8", copy=False))
    parts = (raw_ids, offsets, inputs, segments, weights, targets)
    digest = hashlib.sha256(b"".join(part.digest() for part in parts)).hexdigest()
    return digest, rows, scored


def verify(manifest):
    domains = {
        f"{suite}/{name}": source
        for suite, sources in load_levanter_manifest(manifest).items()
        for name, source in sources.items()
    }
    if domains.keys() != _EXPECTED.keys():
        raise ValueError(
            f"Unexpected or missing domains: {domains.keys() ^ _EXPECTED.keys()}"
        )
    docs = rows = scored = 0
    for name, source in domains.items():
        digest, count, tokens = _fingerprint(source)
        if digest != _EXPECTED[name]:
            raise ValueError(f"{name} differs from Levanter reference, got {digest}")
        docs += len(source)
        rows += count
        scored += tokens
    print(
        f"Matched {len(domains)} domains, {docs:,} documents, {rows:,} rows, {scored:,} scored targets."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    verify(parser.parse_args().manifest)
