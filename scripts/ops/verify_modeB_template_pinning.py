#!/usr/bin/env python
"""Verify that the DrugAssist Mode-B attempts came from the PINNED template.

WHY THIS EXISTS. The Mode-B prompt template was committed and hashed BEFORE a single
attempt was generated (ae10266, author date 2026-12-25 23:32:04, ~30 s before the
generator started), per the binding procedure: one template, no variants, and a weak
result is the result. That commit was then DESTROYED by the 2026-12-25 repo wipe before
it had ever been pushed -- the remote tip at the time was a60c185 and the last push
predated the commit by ~30 minutes. So the commit object cannot be produced.

What CAN be produced is this: every attempt stores the prompt it was generated from, so
the delivered data can be checked against the 46 prompt hashes the manifest recorded.
That is what this script does.

WHAT IT PROVES
    - all 46 queries held ONE constant prompt across their 50 attempts, and
    - all 46 prompt sha256 values and character counts match the pinned manifest.
Therefore the delivered data provably came from the declared template.

THE LIMIT ON THAT CLAIM -- DO NOT UPGRADE THIS WORDING.
MANIFEST_SHA256 below was transcribed from a PRE-WIPE read of the committed
data/baselines/DRUGASSIST_MODEB_TEMPLATE.json. This therefore proves that the generated
prompts match the manifest AS IT WAS READ. It is NOT a cryptographic proof against the
destroyed commit object and must never be described as one. Anyone tempted to call this
"verified against the commit" should stop: the commit is gone, and overstating this is
exactly the kind of upgrade-by-retelling the campaign has been correcting all night.

WHY THE COMPARATOR ITSELF CAN BE TRUSTED
A comparator that has never been shown to FAIL is not evidence. So after the real
comparison this runs TWO negative controls against the same code path -- one corrupting a
hash, one dropping a query -- and exits non-zero unless BOTH are caught. A uniform pass
across a case that must come out differently is treated as a broken instrument.

USAGE
    PYTHONPATH=src python scripts/ops/verify_modeB_template_pinning.py
    # or against another copy of the stream:
    python scripts/ops/verify_modeB_template_pinning.py --attempts /path/to/attempts.jsonl

Exit 0 only when the real comparison matches AND both negative controls fire.
Recorded evidence from this artifact's own run is in
scripts/ops/verify_modeB_template_pinning.evidence.txt, beside this file.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

#: The attempts stream this was verified against. sha256 of the file is asserted below.
DEFAULT_ATTEMPTS = os.path.join(REPO, "data", "baselines", "e1dev_drugassist", "attempts.jsonl")
ATTEMPTS_SHA256 = "51e57830eeb2316a1494f39c5105b03161b0a2c3762e619b23c388b7ee574ed8"

EXPECTED_QUERIES = 46
EXPECTED_ATTEMPTS_PER_QUERY = 50

#: The 46 pinned (query_id -> prompt sha256, prompt chars), transcribed from the pre-wipe
#: read of the committed template manifest. Embedded rather than kept in a sibling data
#: file so the artifact cannot be half-landed: the check and the thing it checks against
#: travel together or not at all.
MANIFEST_SHA256 = {
    "e1_661ce45753788242": (725, "c7c3edbdc98743991be890f2dd8ec5d009d4fda242f748510f53ea66aed3e197"),
    "e1_f3cb0a6be943d16e": (677, "4084528db4dd900c9366dbd483b96d00aa3dd21b40cc1514e9d7fdcd8f0a564b"),
    "e1_c463d7252154a86b": (597, "9dcce6be3c0812d874ec045eccba0e39ca4073df8c7e94b6c00118244b4e42fc"),
    "e1_26cf55d801b8d75f": (697, "3f438cff05a500be2e0402717ed80d30a5b69f738018088527d75c5802f5f76d"),
    "e1_ab948dac04b34e8f": (680, "01d0c46c75d4376e1e5583bae865be81440f2e91a62ee3aef28fb88df3bada48"),
    "e1_1e90917ec424c2c1": (727, "1519bdbf55134831a65d60f1b0e4bd44dded45452445be5b9be1272c69c90633"),
    "e1_bbdb411e67df5c2e": (646, "723c0680e07f7698141efa21bbed1fca9105477bb82d86ebaddd8fbce0822c65"),
    "e1_0e3871dff52b400f": (723, "a77712ffb0e8eafe9f4d11a985ee948a57328d12917a10233f1e0e8f3ff5369d"),
    "e1_07d599b25b9732aa": (754, "664cf8e1375b0b1ac34b0f195050db40235ac8c1288b5a4228216f560bfab372"),
    "e1_d83c21d050d4aa51": (604, "cfed93ba72ad4d0db2c5be976c294972fc1d44b95d9abbb0a6b0637871596abc"),
    "e1_261c09e8ab8ee423": (677, "e1f6e28335e5bbc0018bd2cc2391f7b5bced33dbfb5531d5d1ef5961d628391f"),
    "e1_e6ef5cf1cd7ceedf": (663, "2a982ee44f2f5b91f7aabfe540da728a9acdc75ebeff4d8c38a4d266792442e1"),
    "e1_573ea9bf6ff32dfc": (648, "da0e6cd78795ee5d7e016b7bfa70cc5167d22c797b8dad802765f43ef7f1280e"),
    "e1_684c3e7f4a432f91": (607, "0f66ed1bc5d95000d510ec54fa35a8f0f61ed4201e2c83646475a96cac555835"),
    "e1_964617843e18518c": (789, "e7d806e7a630d3f204a756ea6f8fd34bcea608fd9227289a61dad4db909a0499"),
    "e1_bb8109429bf1ffee": (617, "a147d26db8745910a9c2762c5dd6290f8f3ecb86463ee4cefa4d2080656de203"),
    "e1_616421fedf538d48": (651, "57558ccd18123fb861965233b0b5e4376b1c7eccad4857c777e09a5ce3b35a39"),
    "e1_4826620e6f9def5c": (690, "aa5ff4fa4303cbd36dc1274f922cefac5d03a597372ad72ebfe9fdcc99953c4b"),
    "e1_0dff5138a39ad4fe": (713, "2662f8736667155e42f68a64178b5739914bb467ce85f48b5255137cc4b5e1bf"),
    "e1_9aa77c7a218ed253": (644, "21695d1b97588c3cc85b2444375648d313c99f97adb5b56263629b6cccb5e270"),
    "e1_a7e4aa906b631be2": (668, "e8cd50adbffbcd7dc9ea381bb8a315f782964517173ae8f9c883e1080967b585"),
    "e1_63a96edfe10780dc": (799, "296efc03361c3a75a618e5ed08e9b7f497a8ae197c51906582f58ecd0c4528d2"),
    "e1_4928f96ebbb4ac62": (662, "f060024b60e7c2a927f3d3da45dda8d8cd689fd884304b05cd177835e7b24efd"),
    "e1_272cb64d1d8377af": (676, "b6451651c906371a7d12e0e588b7af6188ba799666587bcbac0cf49287916aed"),
    "e1_4e2ba66eb4e0cdf7": (705, "aaa9b70692ffd53267edd51a7cbb9280e9337666121e19ca72d3a113eaddaa66"),
    "e1_25e97ffcfd943c1c": (626, "e2d7f84b91bc570e9b28feaa75dd10f7653abc0651ef67d66748ed2f9d5b2097"),
    "e1_cbe3b45996a3037a": (772, "5879c1f6712f44c89ca3dde2df856e760ea6f3549ecbe11ce32744d4488b4379"),
    "e1_6103f760954d2cf1": (761, "11e69ec30149f632938f2c7f799a6802488374ae719b2b23da3c1559b70fe6d1"),
    "e1_8909afef21193dbe": (626, "20e413ccb453fbaa6bee00f939708315e495dae3347790117a6bf72e06305e7f"),
    "e1_0cca5293d18ecf57": (715, "711f2c47de3f204e8158ea6a39df91cc4be3795f03f0be827d72d447fb450b7b"),
    "e1_12f19a926809e3dd": (583, "cd4dee6b0dbae4e778b65c046e38ce3780f800df4fedf385a9c089aef8daaaf0"),
    "e1_102406689cca42dd": (750, "f8019d2039ef4011546e738833a6e8975e00c75b6f9d6a092f5b07c27b20bb16"),
    "e1_cbe4fc7dde0113e3": (643, "3d84bb357c228b51bcda75b1e181a6c50ea377172cf6737793142dd4069165fd"),
    "e1_29812b9d1eb54c86": (661, "039179d6397e7296c8046abbd30decdf963be6c260a3f6c65e580167688c637b"),
    "e1_2d33449b6f4c126f": (707, "c7bb26c13abc8a8e42d07e8651285510dc9342765b3a2a1293508974f5382107"),
    "e1_d0d7efc8b86742f6": (695, "4f2b502a03531eef10cd5bc21c1c8c64fff2bb20645dc92d500424405fdae4e7"),
    "e1_064d98b0f6465dc8": (588, "0d26b926cb0c47a0aa84dd1593eb2ae582b0c971b0092fc0ea460d7ea48d0bb0"),
    "e1_d93f83a6cbbb1b4e": (589, "a2e58b333cbf500055b57a0e8478bb302724ed4e68cd65eecd3e751290675def"),
    "e1_e567095229cfece4": (718, "08fdb8f612abff88b883f25fa28ada5dea3c862b034e94bdcda8aa3c7dd42e23"),
    "e1_403bdb79c28f6e43": (655, "7d66f7876012479ff652ee0436bb465203f0254630c622c31c17379e27faf89f"),
    "e1_801452bd4a3e7df0": (761, "5f79eea4ec8b5ee404d15dad1ce63ecf12cf902230a31698932fdb7be3e8b5cd"),
    "e1_143c09fa980be548": (757, "41cbbe97d87cbe9fcf248e797c0257e7f0c6548fa56da2dad6edc6e12feb9283"),
    "e1_a3fccee54506b1cf": (662, "890942ce92bd56554ba09d566c5d25b19d4fb8a694c9bfd38bdacbcfc2098475"),
    "e1_e1c1c17f65b0f3ce": (642, "b106321285950cd6f838616cbfdb6d7c6e312e892da5190f53a746c2a66b9633"),
    "e1_d140712e43b53ea1": (797, "e0e028a556064bbe6a6fd30ea8bc37a4973d20f8a8a6035ac9ae425f8ded4486"),
    "e1_302398ef2c2aeb61": (750, "abc9ff5985402dbdbd61fe5086347775a8f04e3754e67951b85d8848f126c937"),
}


def observed_prompts(path: str) -> dict:
    """Per query, the single prompt its attempts shared, as (chars, sha256).

    A query whose attempts do NOT share one prompt is deliberately omitted, so the
    comparison below reports it as missing rather than silently hashing one of several.
    """
    by = collections.defaultdict(set)
    for line in open(path):
        if line.strip():
            row = json.loads(line)
            by[row["query_id"]].add(row["prompt"])
    out, inconsistent = {}, {}
    for q, prompts in by.items():
        if len(prompts) != 1:
            inconsistent[q] = len(prompts)
            continue
        p = next(iter(prompts))
        out[q] = (len(p), hashlib.sha256(p.encode()).hexdigest())
    return out, inconsistent, len(by)


def compare(manifest: dict, observed: dict, label: str) -> bool:
    """True only when every manifest query is present and matches exactly."""
    missing = sorted(set(manifest) - set(observed))
    extra = sorted(set(observed) - set(manifest))
    shared = sorted(set(manifest) & set(observed))
    mismatched = [q for q in shared if manifest[q] != observed[q]]
    ok = not (missing or extra or mismatched)
    print(f"  [{label}] compared={len(shared)} missing={missing or '[]'} "
          f"extra={extra or '[]'} mismatched={len(mismatched)}")
    for q in mismatched[:3]:
        print(f"      {q}: manifest {manifest[q][1][:16]}/{manifest[q][0]}c  "
              f"stream {observed[q][1][:16]}/{observed[q][0]}c")
    print(f"  [{label}] -> {'ALL MATCH' if ok else 'MISMATCH'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", default=DEFAULT_ATTEMPTS)
    a = ap.parse_args()

    if not os.path.exists(a.attempts):
        print(f"REFUSED: attempts stream not found: {a.attempts}")
        return 2
    digest = hashlib.sha256(open(a.attempts, "rb").read()).hexdigest()
    print(f"attempts: {os.path.relpath(a.attempts, REPO)}")
    print(f"sha256:   {digest}")
    if digest != ATTEMPTS_SHA256:
        # Not fatal: the check is still meaningful on another copy, but say so loudly
        # rather than letting a different stream pass as the verified one.
        print(f"WARNING: stream differs from the verified one ({ATTEMPTS_SHA256}); "
              f"results below describe THIS file, not the shipped stream.")

    obs, inconsistent, n_q = observed_prompts(a.attempts)
    print(f"queries: {n_q}  with one constant prompt across their attempts: {len(obs)}")
    if inconsistent:
        print(f"  queries whose attempts did NOT share one prompt: {inconsistent}")
    if n_q != EXPECTED_QUERIES:
        print(f"REFUSED: expected {EXPECTED_QUERIES} queries, found {n_q}")
        return 2

    print("\nREAL COMPARISON")
    real = compare(MANIFEST_SHA256, obs, "real")

    # ---- negative controls: the comparator must FAIL on a case that must differ -------
    print("\nNEGATIVE CONTROLS (the comparator must catch each of these)")
    bad = copy.deepcopy(obs)
    victim = sorted(bad)[0]
    bad[victim] = (bad[victim][0], "0" * 64)
    caught_corrupt = not compare(MANIFEST_SHA256, bad, f"corrupted {victim}")

    bad2 = copy.deepcopy(obs)
    dropped = sorted(bad2)[1]
    del bad2[dropped]
    caught_drop = not compare(MANIFEST_SHA256, bad2, f"dropped {dropped}")

    controls_live = caught_corrupt and caught_drop
    print(f"\nINSTRUMENT IS LIVE: {controls_live}")
    if not controls_live:
        print("REFUSED: a control did not fire, so the 'ALL MATCH' above is not evidence. "
              "Treat the comparator as broken until this is explained.")
        return 3
    print(f"RESULT TRUSTWORTHY: {real and controls_live}")
    print("\nNOTE: proves the prompts match the manifest AS IT WAS READ pre-wipe. "
          "NOT a cryptographic proof against the destroyed commit ae10266.")
    return 0 if real else 1


if __name__ == "__main__":
    raise SystemExit(main())
