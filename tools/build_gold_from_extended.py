#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

LABEL2ID = {"entailment": 0, "neutral": 1, "contradiction": 2}


def _tokenize_with_char_spans(text: str) -> List[Tuple[str, int, int]]:
    out = []
    i, n = 0, len(text)
    while i < n:
        # skip whitespace
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        j = i
        while j < n and not text[j].isspace():
            j += 1
        out.append((text[i:j], i, j))
        i = j
    return out


def _char_to_token_span(tokens: List[Tuple[str, int, int]], cstart: int, cend: int) -> Optional[Tuple[int, int]]:
    tstart, tend = None, None
    for ti, (_, s, e) in enumerate(tokens):
        if e <= cstart:
            continue
        if s >= cend:
            break
        if tstart is None:
            tstart = ti
        tend = ti
    if tstart is None or tend is None or tstart > tend:
        return None
    return (tstart, tend)


def _span_text(tokens: List[Tuple[str, int, int]], tspan: Tuple[int, int]) -> str:
    s, e = tspan
    return " ".join(tok for tok, _, _ in tokens[s : e + 1])


def _majority_label(labels: List[str]) -> str:
    if not labels:
        return "UNK"
    c = Counter(labels)
    return c.most_common(1)[0][0]


def _center_token_index(tstart: int, tend: int) -> int:
    return (tstart + tend) // 2


def _pairs_key(s1: Tuple[int, int], s2: Tuple[int, int]) -> Tuple[int, int, int, int]:
    return (s1[0], s1[1], s2[0], s2[1])


def _ensure_outdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _write_jsonl(path: Path, rows: List[Dict]) -> int:
    _ensure_outdir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _manifest(path: Path) -> Dict:
    return {"paths": [str(path)]}


def build_gold(
    source: Path,
    outdir: Path,
    derive_token_pairs_from_spans: str = "none",
    splits_json: Optional[Path] = None,
    make_manifests: bool = False,
) -> None:
    assert derive_token_pairs_from_spans in {"none", "center", "all"}
    splits = None
    if splits_json and splits_json.exists():
        with open(splits_json, "r", encoding="utf-8") as f:
            splits_data = json.load(f)
            splits = splits_data.get("splits", splits_data)


    buckets = {
        "all": {
            "span_pairs": [],
            "token_pairs": [],
            "token_highlights": [],
        }
    }
    if splits:
        for s in ("train", "dev", "test"):
            buckets[s] = {"span_pairs": [], "token_pairs": [], "token_highlights": []}

    n_lines = 0
    n_kept = 0
    n_low_pairs = 0
    n_high_pairs = 0
    n_token_high_sent1 = 0
    n_token_high_sent2 = 0

    with open(source, "r", encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            idx = o["id"]
            prem = o["premise"]
            hyp = o["hypothesis"]
            label = LABEL2ID.get(o.get("label", "neutral"), 1)


            t1 = _tokenize_with_char_spans(prem)
            t2 = _tokenize_with_char_spans(hyp)

            gold_span_pairs = {}
            gold_token_pairs = {}
            tokens_sent1 = set()
            tokens_sent2 = set()

            for rel in o.get("relations", []):
                level = str(rel.get("level", "")).lower().strip()
                s1 = _char_to_token_span(t1, int(rel["start_premise"]), int(rel["end_premise"]))
                s2 = _char_to_token_span(t2, int(rel["start_hypothesis"]), int(rel["end_hypothesis"]))
                if s1 is None or s2 is None:
                    continue

                maj_label = _majority_label(rel.get("labels", []))

                part1 = {
                    "start_token_index": int(s1[0]),
                    "end_token_index": int(s1[1]),
                    "text": _span_text(t1, s1),
                }
                part2 = {
                    "start_token_index": int(s2[0]),
                    "end_token_index": int(s2[1]),
                    "text": _span_text(t2, s2),
                }
                rec_pair = {
                    "score": 1.0,
                    "level": level,
                    "relation": maj_label,
                    "part1": part1,
                    "part2": part2,
                }


                if level == "high":
                    gold_span_pairs[_pairs_key(s1, s2)] = rec_pair
                    n_high_pairs += 1
                else:
                    gold_token_pairs[_pairs_key(s1, s2)] = rec_pair
                    n_low_pairs += 1


                for i in range(s1[0], s1[1] + 1):
                    tokens_sent1.add(i)
                for j in range(s2[0], s2[1] + 1):
                    tokens_sent2.add(j)


                if level == "high" and derive_token_pairs_from_spans != "none":
                    if derive_token_pairs_from_spans == "center":
                        i = _center_token_index(s1[0], s1[1])
                        j = _center_token_index(s2[0], s2[1])
                        tp_s1, tp_s2 = (i, i), (j, j)
                        key = _pairs_key(tp_s1, tp_s2)
                        gold_token_pairs[key] = {
                            "score": 1.0,
                            "level": "low-derived",
                            "relation": maj_label,
                            "part1": {
                                "start_token_index": i,
                                "end_token_index": i,
                                "text": t1[i][0],
                            },
                            "part2": {
                                "start_token_index": j,
                                "end_token_index": j,
                                "text": t2[j][0],
                            },
                        }
                    elif derive_token_pairs_from_spans == "all":
                        for i in range(s1[0], s1[1] + 1):
                            for j in range(s2[0], s2[1] + 1):
                                key = _pairs_key((i, i), (j, j))
                                gold_token_pairs[key] = {
                                    "score": 1.0,
                                    "level": "low-derived",
                                    "relation": maj_label,
                                    "part1": {
                                        "start_token_index": i,
                                        "end_token_index": i,
                                        "text": t1[i][0],
                                    },
                                    "part2": {
                                        "start_token_index": j,
                                        "end_token_index": j,
                                        "text": t2[j][0],
                                    },
                                }


            row_span_pairs = {
                "idx": idx,
                "part1": prem,
                "part2": hyp,
                "label_index": label,
                "generated_relation": list(gold_span_pairs.values()),
            }
            row_token_pairs = {
                "idx": idx,
                "part1": prem,
                "part2": hyp,
                "label_index": label,
                "generated_relation": list(gold_token_pairs.values()),
            }
            row_token_highlights = {
                "idx": idx,
                "part1": prem,
                "part2": hyp,
                "label_index": label,
                "generated_relation_for_sent1": [
                    {
                        "score": 1.0,
                        "phrase": {
                            "start_token_index": int(i),
                            "end_token_index": int(i),
                            "text": t1[i][0],
                        },
                        "sentence_mark": "sent1",
                    }
                    for i in sorted(tokens_sent1)
                ],
                "generated_relation_for_sent2": [
                    {
                        "score": 1.0,
                        "phrase": {
                            "start_token_index": int(j),
                            "end_token_index": int(j),
                            "text": t2[j][0],
                        },
                        "sentence_mark": "sent2",
                    }
                    for j in sorted(tokens_sent2)
                ],
            }


            if splits:
                split_name = None
                for s in ("train", "dev", "test"):
                    if idx in set(splits.get(s, [])):
                        split_name = s
                        break
                if split_name is None:
                    continue
                B = buckets[split_name]
                B["span_pairs"].append(row_span_pairs)
                B["token_pairs"].append(row_token_pairs)
                B["token_highlights"].append(row_token_highlights)
            else:
                B = buckets["all"]
                B["span_pairs"].append(row_span_pairs)
                B["token_pairs"].append(row_token_pairs)
                B["token_highlights"].append(row_token_highlights)

            n_kept += 1
            n_token_high_sent1 += len(row_token_highlights["generated_relation_for_sent1"])
            n_token_high_sent2 += len(row_token_highlights["generated_relation_for_sent2"])


    _ensure_outdir(outdir)
    written = []

    def _dump_set(split_key: str, suffix: str, rows: List[Dict]) -> Path:
        name = f"gold_{suffix}.jsonl" if split_key == "all" else f"gold_{suffix}_{split_key}.jsonl"
        p = outdir / name
        _write_jsonl(p, rows)
        return p

    manifests = {}
    for split_key, sets in buckets.items():
        if not sets["span_pairs"] and not sets["token_pairs"] and not sets["token_highlights"]:
            continue
        p_span = _dump_set(split_key, "span_pairs", sets["span_pairs"])
        p_tokp = _dump_set(split_key, "token_pairs", sets["token_pairs"])
        p_high = _dump_set(split_key, "token_highlights", sets["token_highlights"])
        written.extend([p_span, p_tokp, p_high])

        if make_manifests:
            manifests.setdefault("span_pairs", []).append(p_span)
            manifests.setdefault("token_pairs", []).append(p_tokp)
            manifests.setdefault("token_highlights", []).append(p_high)


    if make_manifests:
        cfg_dir = Path("configs")
        cfg_dir.mkdir(parents=True, exist_ok=True)

        def _write_yaml(cfg_path: Path, paths: List[Path]):
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("paths:\n")
                for p in paths:
                    f.write(f"  - {p}\n")

        _write_yaml(cfg_dir / "gold_span_pairs_snli.yml", manifests.get("span_pairs", []))
        _write_yaml(cfg_dir / "gold_token_pairs_snli.yml", manifests.get("token_pairs", []))
        _write_yaml(cfg_dir / "gold_token_highlights_snli.yml", manifests.get("token_highlights", []))

    # Stats
    print("==========================================")
    print(f"[build-gold] Source: {source}")
    print(f"[build-gold] Instances kept: {n_kept} / {n_lines}")
    print(f"[build-gold] Token-pair (low / derived): {n_low_pairs} (+ derived if enabled)")
    print(f"[build-gold] Span-pair (high):          {n_high_pairs}")
    print(f"[build-gold] Token-highlights sent1:    {n_token_high_sent1}")
    print(f"[build-gold] Token-highlights sent2:    {n_token_high_sent2}")
    print("[build-gold] Wrote:")
    for p in written:
        print(f"  - {p}")
    if make_manifests:
        print("[build-gold] Manifests:")
        print("  - configs/gold_span_pairs_snli.yml")
        print("  - configs/gold_token_pairs_snli.yml")
        print("  - configs/gold_token_highlights_snli.yml")
    print("==========================================")

def main():
    ap = argparse.ArgumentParser("build_gold_from_extended")
    ap.add_argument("--source", required=True, help="dataset/snli_extended.jsonl")
    ap.add_argument("--outdir", required=True, help="")
    ap.add_argument(
        "--derive-token-pairs-from-spans",
        choices=["none", "center", "all"],
        default="none",
        help="",
    )
    ap.add_argument("--splits", help="")
    ap.add_argument("--make-manifests", action="store_true", help="store the created golden explanation paths into the corresponding ymls")
    args = ap.parse_args()

    build_gold(
        source=Path(args.source),
        outdir=Path(args.outdir),
        derive_token_pairs_from_spans=args.derive_token_pairs_from_spans,
        splits_json=Path(args.splits) if args.splits else None,
        make_manifests=bool(args.make_manifests),
    )

if __name__ == "__main__":
    main()
