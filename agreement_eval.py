#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Set

import numpy as np
from sklearn.metrics import average_precision_score


try:
    from explain_interactions.utils import read_json_or_yml
except Exception:
    def read_json_or_yml(p: str) -> Dict[str, Any]:
        with open(p, "r", encoding="utf-8") as f:
            if p.endswith((".yml", ".yaml")):
                import yaml
                return yaml.safe_load(f)
            return json.load(f)

Json = Dict[str, Any]



def _normalize_paths_arg(arg) -> List[str]:
    if arg is None:
        return []
    if isinstance(arg, (list, tuple)):
        return [str(p).strip() for p in arg if str(p).strip()]
    if isinstance(arg, str):
        a = arg.strip()
        if a.endswith((".yml", ".yaml", ".json")) and os.path.exists(a):
            cfg = read_json_or_yml(a)
            ps = cfg.get("paths", [])
            if isinstance(ps, str):
                ps = [p.strip() for p in ps.split(",") if p.strip()]
            return [str(p).strip() for p in ps]
        if "," in a:
            return [p.strip() for p in a.split(",") if p.strip()]
        return [a]
    raise TypeError(f"Unsupported paths arg type: {type(arg)}")


def _iter_jsonl(paths: Sequence[str]) -> Iterable[Json]:
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue



def _ae_ranked_units(
    rec: Json,
    unit: str,
    score_key: str = "score",
) -> List[Any]:
    """
    read explanations according to the type
    """
    if unit == "highlight":
        xs: List[Tuple[int, Dict[str, Any]]] = []
        for e in rec.get("generated_relation_for_sent1", []):
            xs.append((1, e))
        for e in rec.get("generated_relation_for_sent2", []):
            xs.append((2, e))
        xs = sorted(xs, key=lambda t: float(t[1].get(score_key, 0.0)), reverse=True)
        return [{"sent": sid, **d} for (sid, d) in xs]

    xs = sorted(rec.get("generated_relation", []), key=lambda d: float(d.get(score_key, 0.0)), reverse=True)
    return xs



def _gold_token_set_from_record(
    rec: Json,
    schema: str,
    sent1_spans_field: Optional[str] = None,
    sent2_spans_field: Optional[str] = None,
    sent1_tokens_field: Optional[str] = None,
    sent2_tokens_field: Optional[str] = None,
) -> Set[Tuple[int,int]]:
    gold: Set[Tuple[int,int]] = set()

    if schema == "span_lists_per_sentence":
        f1 = sent1_spans_field or "gold_spans_sent1"
        f2 = sent2_spans_field or "gold_spans_sent2"
        for s, ff in [(1,f1),(2,f2)]:
            for sp in rec.get(ff, []) or []:
                st = int(sp.get("start_token_index", 0)); en = int(sp.get("end_token_index", -1))
                if en >= st:
                    for i in range(st, en+1):
                        gold.add((s, i))
        return gold

    if schema == "token_lists_per_sentence":
        f1 = sent1_tokens_field or "gold_tokens_sent1"
        f2 = sent2_tokens_field or "gold_tokens_sent2"
        for s, ff in [(1,f1),(2,f2)]:
            for i in rec.get(ff, []) or []:
                gold.add((s, int(i)))
        return gold

    if schema == "highlight_phrases_per_sentence":
        f1 = sent1_tokens_field or "generated_relation_for_sent1"
        f2 = sent2_tokens_field or "generated_relation_for_sent2"
        for s, ff in [(1, f1), (2, f2)]:
            for item in rec.get(ff, []) or []:
                ph = item.get("phrase", item)  # tolerate either nested or flat
                st = int(ph.get("start_token_index", 0))
                en = int(ph.get("end_token_index", -1))
                if en >= st:
                    for i in range(st, en+1):
                        gold.add((s, i))
        return gold

    raise ValueError(f"Unsupported gold token schema: {schema}")


def _gold_pairs_from_record(
    rec: Json,
    field: Optional[str] = None,
) -> Set[Tuple[Tuple[int,int], Tuple[int,int]]]:
    fname = field or "gold_pairs"
    out: Set[Tuple[Tuple[int,int], Tuple[int,int]]] = set()
    for p in rec.get(fname, []) or []:
        p1 = p.get("part1", {}); p2 = p.get("part2", {})
        s1 = (int(p1.get("start_token_index", 0)), int(p1.get("end_token_index", -1)))
        s2 = (int(p2.get("start_token_index", 0)), int(p2.get("end_token_index", -1)))
        out.add((s1, s2))
    return out



def _load_dynamic_budgets(file_path: Optional[str], top_k_span: int) -> Dict[str, int]:
    """
    read token number from the given budge file according to the span pairs
    """
    budgets: Dict[str, int] = {}
    if not file_path:
        return budgets
    field = f"num_total_num_of_tokens_from_two_top_{top_k_span}_expl"
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line); i = o.get("idx")
            if i and (field in o):
                budgets[i] = int(o[field])
    return budgets



def _units_to_token_set(
    ranked_units: List[Any],
    max_tokens: int,
    unit: str,
) -> List[Tuple[int, Set[Tuple[int,int]]]]:

    out: List[Tuple[int, Set[Tuple[int,int]]]] = []

    cumul_snapshots: List[Tuple[Set[int], Set[int]]] = []
    cur1: Set[int] = set(); cur2: Set[int] = set()

    if unit == "highlight":
        for u in ranked_units:
            s = int(u["sent"])
            st = int(u["phrase"]["start_token_index"]); en = int(u["phrase"]["end_token_index"])
            if s == 1:
                for i in range(st, en+1): cur1.add(i)
            else:
                for j in range(st, en+1): cur2.add(j)
            cumul_snapshots.append((set(cur1), set(cur2)))
    else:
        for p in ranked_units:
            p1 = p["part1"]; p2 = p["part2"]
            st1, en1 = int(p1["start_token_index"]), int(p1["end_token_index"])
            st2, en2 = int(p2["start_token_index"]), int(p2["end_token_index"])
            for i in range(st1, en1+1): cur1.add(i)
            for j in range(st2, en2+1): cur2.add(j)
            cumul_snapshots.append((set(cur1), set(cur2)))

    for u in range(1, max_tokens+1):
        chosen = None
        for c1, c2 in cumul_snapshots:
            if (len(c1) + len(c2)) >= u:
                chosen = (c1, c2); break
        if chosen is None:
            break
        c1, c2 = chosen
        tokset: Set[Tuple[int,int]] = {(1, i) for i in c1}
        tokset.update({(2, j) for j in c2})
        out.append((u, tokset))
    return out


def _units_to_interaction_set(
    ranked_units: List[Any],
    max_tokens: int,
    unit: str,
) -> List[Tuple[int, Set[Tuple[Tuple[int,int], Tuple[int,int]]]]]:

    assert unit in ("token-pair","span-pair"), "pairs needed"
    cumul_pairs: List[Tuple[Set[int], Set[int], Set[Tuple[Tuple[int,int],Tuple[int,int]]]]] = []
    cur1: Set[int] = set(); cur2: Set[int] = set()
    curpairs: Set[Tuple[Tuple[int,int], Tuple[int,int]]] = set()

    for p in ranked_units:
        st1, en1 = int(p["part1"]["start_token_index"]), int(p["part1"]["end_token_index"])
        st2, en2 = int(p["part2"]["start_token_index"]), int(p["part2"]["end_token_index"])
        for i in range(st1, en1+1): cur1.add(i)
        for j in range(st2, en2+1): cur2.add(j)
        curpairs.add(((st1, en1), (st2, en2)))
        cumul_pairs.append((set(cur1), set(cur2), set(curpairs)))

    out: List[Tuple[int, Set[Tuple[Tuple[int,int], Tuple[int,int]]]]] = []
    for u in range(1, max_tokens+1):
        chosen = None
        for c1, c2, cp in cumul_pairs:
            if (len(c1)+len(c2)) >= u:
                chosen = (c1, c2, cp); break
        if chosen is None:
            break
        _, _, cp = chosen
        out.append((u, cp))
    return out


def _precision_recall(pred: Set[Any], gold: Set[Any]) -> Tuple[float, float]:
    if len(pred) == 0:
        return (1.0 if len(gold) == 0 else 0.0), (0.0 if len(gold) > 0 else 1.0)
    inter = len(pred & gold)
    p = inter / max(1, len(pred))
    r = inter / max(1, len(gold))
    return p, r


def _average_precision(points: List[Tuple[float,float]]) -> float:

    if not points:
        return 0.0
    pts = sorted(points, key=lambda t: t[0])
    ap = 0.0
    prev_r = 0.0
    for r, p in pts:
        r = float(r); p = float(p)
        if r > prev_r:
            ap += (r - prev_r) * p
            prev_r = r
    return ap



def _load_index(rec_iter: Iterable[Json]) -> Dict[str, Json]:
    out: Dict[str, Json] = {}
    for o in rec_iter:
        i = o.get("idx")
        if i and i not in out:
            out[i] = o
    return out


def _compute_map_for_unit_level(
    ae_idx: Dict[str, Json],
    gold_idx: Dict[str, Json],
    unit: str,
    level: str,
    budgets: Dict[str, int],
    fixed_top_k: Optional[int],
    gold_token_schema: Optional[str],
    gold_pair_field: Optional[str],
    gold_sent1_spans_field: Optional[str],
    gold_sent2_spans_field: Optional[str],
    gold_sent1_tokens_field: Optional[str],
    gold_sent2_tokens_field: Optional[str],
    include_empty_gold: bool,
    score_key: str = "score",
) -> Tuple[float, int, int]:
    aps: List[float] = []
    n_total = 0
    n_skipped = 0

    gold_token_sets: Dict[str, Set[Tuple[int,int]]] = {}
    gold_pair_sets : Dict[str, Set[Tuple[Tuple[int,int], Tuple[int,int]]]] = {}

    if level == "token":
        assert gold_token_schema is not None, "--gold-token-schema is required for level=token"
        for i, g in gold_idx.items():
            gold_token_sets[i] = _gold_token_set_from_record(
                g, schema=gold_token_schema,
                sent1_spans_field=gold_sent1_spans_field, sent2_spans_field=gold_sent2_spans_field,
                sent1_tokens_field=gold_sent1_tokens_field, sent2_tokens_field=gold_sent2_tokens_field,
            )
    else:
        for i, g in gold_idx.items():
            gold_pair_sets[i] = _gold_pairs_from_record(g, field=gold_pair_field)

    for i, rec in ae_idx.items():
        n_total += 1
        if i not in gold_idx:
            n_skipped += 1
            continue

        ranked = _ae_ranked_units(rec, unit=unit, score_key=score_key)
        if len(ranked) == 0:
            n_skipped += 1
            continue

        # token budget
        budget_tokens = budgets.get(i)
        if budget_tokens is None:
            token_tracks = _units_to_token_set(ranked, 10**6, unit)
            budget_tokens = token_tracks[-1][0] if token_tracks else 0

        if budget_tokens <= 0:
            n_skipped += 1
            continue

        if level == "token":
            gold = gold_token_sets.get(i, set())
            if (not include_empty_gold) and (len(gold) == 0):
                n_skipped += 1
                continue
            tracks = _units_to_token_set(ranked, budget_tokens, unit)
            pr: List[Tuple[float,float]] = []
            for _, pred_tokens in tracks:
                p,r = _precision_recall(pred_tokens, gold)
                pr.append((r,p))
            ap = _average_precision(pr)
            aps.append(ap)
        else:
            if unit == "highlight":
                n_skipped += 1
                continue
            gold = gold_pair_sets.get(i, set())
            if (not include_empty_gold) and (len(gold) == 0):
                n_skipped += 1
                continue
            tracks = _units_to_interaction_set(ranked, budget_tokens, unit)
            pr: List[Tuple[float,float]] = []
            for _, pred_pairs in tracks:
                p,r = _precision_recall(pred_pairs, gold)
                pr.append((r,p))
            ap = _average_precision(pr)
            aps.append(ap)

    MAP = float(np.nanmean(aps)) if aps else 0.0
    return MAP, n_total, n_skipped



def _pair_key(p: Dict[str, Any]) -> Tuple[Tuple[int,int], Tuple[int,int]]:
    st1 = int(p["part1"]["start_token_index"]); en1 = int(p["part1"]["end_token_index"])
    st2 = int(p["part2"]["start_token_index"]); en2 = int(p["part2"]["end_token_index"])
    return ((st1, en1), (st2, en2))


def _overlap_len(a: Tuple[int,int], b: Tuple[int,int]) -> int:
    st = max(a[0], b[0]); en = min(a[1], b[1])
    return max(0, en - st + 1)


def _best_overlap_match(
    pred_key: Tuple[Tuple[int,int], Tuple[int,int]],
    gold_keys: Set[Tuple[Tuple[int,int], Tuple[int,int]]],
    min_overlap_tokens: int,
    strict_gt: bool = True,
) -> Optional[Tuple[Tuple[int,int], Tuple[int,int]]]:
    best = None
    best_score = -1
    for g in gold_keys:
        o1 = _overlap_len(pred_key[0], g[0])
        o2 = _overlap_len(pred_key[1], g[1])
        cond = (o1 > min_overlap_tokens and o2 > min_overlap_tokens) if strict_gt \
               else (o1 >= min_overlap_tokens and o2 >= min_overlap_tokens)
        if cond:
            sc = o1 + o2
            if sc > best_score:
                best = g
                best_score = sc
    return best


def _compute_map_ranking_interaction(
    ae_idx: Dict[str, Json],
    gold_idx: Dict[str, Json],
    unit: str,
    gold_pair_field: Optional[str],
    score_key: str,
    match_mode: str,
    min_overlap_tokens: int,
    include_empty_gold: bool,
) -> Tuple[float, int, int]:
    assert unit in ("token-pair", "span-pair")
    aps: List[float] = []
    n_total = 0
    n_skipped = 0

    for idx, ae_rec in ae_idx.items():
        n_total += 1
        gold_rec = gold_idx.get(idx)
        if gold_rec is None:
            n_skipped += 1
            continue

        # ranked predictions
        preds = _ae_ranked_units(ae_rec, unit=unit, score_key=score_key)
        if len(preds) == 0:
            n_skipped += 1
            continue

        # gold keys
        gold_pairs = _gold_pairs_from_record(gold_rec, field=gold_pair_field)
        if (not include_empty_gold) and (len(gold_pairs) == 0):
            n_skipped += 1
            continue


        min_pred_score = float(preds[-1].get(score_key, 0.0))
        baseline = min_pred_score - 1.0


        scored: Dict[Tuple[Tuple[int,int], Tuple[int,int]], Tuple[int, float]] = {
            g: (1, baseline) for g in gold_pairs
        }
        gold_keys_set = set(gold_pairs)


        for p in preds:
            pkey = _pair_key(p)
            pscore = float(p.get(score_key, 0.0))

            if match_mode in ("exact", "complete"):
                if pkey in gold_keys_set:
                    scored[pkey] = (1, pscore)
                else:
                    scored[pkey] = (0, pscore)  # unmatched negative
            elif match_mode == "overlap":
                if pkey in gold_keys_set:
                    scored[pkey] = (1, pscore)
                else:
                    match = _best_overlap_match(
                        pkey, gold_keys_set, min_overlap_tokens=min_overlap_tokens, strict_gt=True
                    )
                    if match is not None:
                        scored[match] = (1, pscore)  # assign-to-gold
                    else:
                        scored[pkey] = (0, pscore)
            else:
                raise ValueError(f"Unsupported --interaction-match: {match_mode}")


        values = list(scored.values())  # [(y_true, score), ...]
        if (not include_empty_gold) and (not any(y for (y, _) in values)):
            n_skipped += 1
            continue

        values_sorted = sorted(values, key=lambda t: t[1], reverse=True)
        y_true = [int(y) for (y, _) in values_sorted]
        y_score = [float(s) for (_, s) in values_sorted]

        ap = float(average_precision_score(y_true, y_score))
        aps.append(ap)

    MAP = float(np.nanmean(aps)) if aps else 0.0
    return MAP, n_total, n_skipped



def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        "agreement_eval",
        description="Agreement with human annotations",
    )
    sub = p.add_subparsers(dest="cmd")

    pe = sub.add_parser("eval", help="Compute MAP.")
    pe.add_argument("--unit", required=True, choices=["highlight","token-pair","span-pair"],
                    help="Type of explanations.")
    pe.add_argument("--level", required=True, choices=["token","interaction"],
                    help="Evaluation level.")
    pe.add_argument("--ae-paths", required=True,
                    help="explanation file path")
    pe.add_argument("--gold-paths", required=True,
                    help="golden explanation file path")

    pe.add_argument("--eval-mode", choices=["dynamic","ranking"], default="dynamic",
                    help="dynamic: per-instance token-budget AP; ranking: without budget")
    # dynamic budgets
    pe.add_argument("--budgets-file", help="file recording the per instance token num within  top3 span pairs")
    pe.add_argument("--top_k_span", type=int, default=3,
                    help="for specifying the span pairs considered per instance")
    pe.add_argument("--score-key", default="score", help="")


    pe.add_argument("--gold-token-schema",
                    choices=["span_lists_per_sentence","token_lists_per_sentence","highlight_phrases_per_sentence"],
                    help="when --level=token.")
    pe.add_argument("--gold-pair-field", help="default: gold_pairs")
    pe.add_argument("--gold-sent1-spans-field", help="")
    pe.add_argument("--gold-sent2-spans-field", help="")
    pe.add_argument("--gold-sent1-tokens-field", help="")
    pe.add_argument("--gold-sent2-tokens-field", help="")


    pe.add_argument("--interaction-match", choices=["exact","complete","overlap"], default="exact",
                    help="Match predictions to gold in ranking mode.")
    pe.add_argument("--min-overlap-tokens", type=int, default=2,
                    help="Used with --interaction-match overlap.")

    # gold-empty handling
    pe.add_argument("--include-empty-gold", action="store_true", default=False,
                    help="")

    pe.add_argument("--save-details", help="output result file path")

    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)

    if args.cmd == "eval":
        ae_paths   = _normalize_paths_arg(args.ae_paths)
        gold_paths = _normalize_paths_arg(args.gold_paths)

        if len(ae_paths) == 0:
            raise ValueError("No explanation file")
        if len(gold_paths) == 0:
            raise ValueError("No gold file")
        if args.level == "token" and not args.gold_token_schema:
            raise ValueError("--gold-token-schema is required")

        ae_idx   = _load_index(_iter_jsonl(ae_paths))
        gold_idx = _load_index(_iter_jsonl(gold_paths))

        if args.eval_mode == "dynamic":
            budgets  = _load_dynamic_budgets(args.budgets_file, args.top_k_span)
            MAP, n_total, n_skipped = _compute_map_for_unit_level(
                ae_idx=ae_idx,
                gold_idx=gold_idx,
                unit=args.unit,
                level=args.level,
                budgets=budgets,
                fixed_top_k=None,
                gold_token_schema=args.gold_token_schema,
                gold_pair_field=args.gold_pair_field,
                gold_sent1_spans_field=args.gold_sent1_spans_field,
                gold_sent2_spans_field=args.gold_sent2_spans_field,
                gold_sent1_tokens_field=args.gold_sent1_tokens_field,
                gold_sent2_tokens_field=args.gold_sent2_tokens_field,
                include_empty_gold=args.include_empty_gold,
                score_key=args.score_key,
            )
            out = {
                "unit": args.unit,
                "level": args.level,
                "mode": "dynamic",
                "MAP": MAP,
                "n_total_ids": n_total,
                "n_skipped": n_skipped,
                "coverage_pct": 0.0 if n_total == 0 else float(100.0*(n_total-n_skipped)/n_total)
            }

        elif args.eval_mode == "ranking":
            if args.level != "interaction":
                raise ValueError("--eval-mode ranking is supported for level=interaction only.")
            if args.unit == "highlight":
                raise ValueError("ranking mode for interaction requires --unit token-pair or span-pair, not highlight.")
            match_mode = "exact" if args.interaction_match == "complete" else args.interaction_match
            MAP, n_total, n_skipped = _compute_map_ranking_interaction(
                ae_idx=ae_idx,
                gold_idx=gold_idx,
                unit=args.unit,
                gold_pair_field=args.gold_pair_field,
                score_key=args.score_key,
                match_mode=match_mode,
                min_overlap_tokens=int(args.min_overlap_tokens),
                include_empty_gold=args.include_empty_gold,
            )
            out = {
                "unit": args.unit,
                "level": args.level,
                "mode": "ranking",
                "match": args.interaction_match,
                "MAP": MAP,
                "n_total_ids": n_total,
                "n_skipped": n_skipped,
                "coverage_pct": 0.0 if n_total == 0 else float(100.0*(n_total-n_skipped)/n_total)
            }
        else:
            raise ValueError(f"Unsupported --eval-mode: {args.eval_mode}")

        print(json.dumps(out, indent=2, ensure_ascii=False))

        if args.save_details:
            Path(args.save_details).parent.mkdir(parents=True, exist_ok=True)
            with open(args.save_details, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
        return

    p.print_help()


if __name__ == "__main__":
    main()
