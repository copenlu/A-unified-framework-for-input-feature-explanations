#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional, Tuple

Json = Dict[str, Any]
def _normalize_paths_arg(arg) -> List[str]:
    if arg is None:
        return []
    if isinstance(arg, (list, tuple)):
        return [str(p).strip() for p in arg if str(p).strip()]
    if isinstance(arg, str):
        a = arg.strip()
        if a.endswith((".yml", ".yaml", ".json")) and os.path.exists(a):
            try:
                import yaml  # optional
                with open(a, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
            except Exception:
                with open(a, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            ps = cfg.get("paths", [])
            if isinstance(ps, str):
                ps = [p.strip() for p in ps.split(",") if p.strip()]
            return [str(p).strip() for p in ps]
        if "," in a:
            return [p.strip() for p in a.split(",") if p.strip()]
        return [a]
    raise TypeError(f"Unsupported paths arg type: {type(arg)}")

def _iter_jsonl(paths: List[str]) -> Iterable[Json]:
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

def _get_idx(rec: Json) -> Optional[str]:
    idx = rec.get("idx")
    if idx is None:
        return None
    return idx[0] if isinstance(idx, list) and idx else idx

def _scores_from_record(rec: Json, unit: str, score_key: str) -> List[float]:
    scores: List[float] = []
    if unit == "highlight":
        for e in rec.get("generated_relation_for_sent1", []) or []:
            try:
                scores.append(float(e.get(score_key, 0.0)))
            except Exception:
                pass
        for e in rec.get("generated_relation_for_sent2", []) or []:
            try:
                scores.append(float(e.get(score_key, 0.0)))
            except Exception:
                pass
    else:
        for e in rec.get("generated_relation", []) or []:
            try:
                scores.append(float(e.get(score_key, 0.0)))
            except Exception:
                pass
    scores.sort(reverse=True)
    return scores


def _load_k_per_instance(path: str) -> Dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "per_instance" in obj and isinstance(obj["per_instance"], dict):
        raw = obj["per_instance"]
    else:
        raw = obj
    out: Dict[str, int] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = int(v)
        except Exception:
            continue
    return out

def _aggregate(vals: List[int], how: str) -> float:
    if not vals:
        return 0.0
    if how == "mean":
        return float(mean(vals))
    if how == "median":
        return float(median(vals))
    if how == "max":
        return float(max(vals))
    if how == "min":
        return float(min(vals))
    if how == "sum":
        return float(sum(vals))
    raise ValueError(f"Unsupported agg: {how}")

def _round_float(v: float, how: str) -> int:
    import math
    if how == "round":
        return int(round(v))
    if how == "floor":
        return int(math.floor(v))
    if how == "ceil":
        return int(math.ceil(v))
    raise ValueError(f"Unsupported rounding: {how}")

def _kx_from_span_jsonls(paths: List[str], score_key: str, score_threshold: Optional[float]) -> Dict[str, List[int]]:
    acc: Dict[str, List[int]] = {}
    for p in paths:
        local: Dict[str, int] = {}
        for rec in _iter_jsonl([p]):
            idx = _get_idx(rec)
            if not idx:
                continue
            items = rec.get("generated_relation", []) or []
            if score_threshold is None:
                c = len(items)
            else:
                c = 0
                for e in items:
                    try:
                        if float(e.get(score_key, 0.0)) > float(score_threshold):
                            c += 1
                    except Exception:
                        pass
            local[idx] = int(c)
        for i, c in local.items():
            acc.setdefault(i, []).append(c)
    return acc


def _complexity_topk(scores_sorted_desc: List[float], k: int, mode: str) -> float:
    if k <= 0 or not scores_sorted_desc:
        return 0.0
    use = scores_sorted_desc[: min(k, len(scores_sorted_desc))]

    vals: List[float] = []
    if mode == "all":
        for s in use:
            if s == 0.0:
                continue
            vals.append(abs(float(s)))
    elif mode == "only_positive":
        for s in use:
            s = float(s)
            if s > 0.0:
                vals.append(s)
    else:
        raise ValueError("must be 'all' or 'only_positive'")

    if not vals:
        return 0.0
    Z = sum(vals)
    if Z <= 0.0:
        return 0.0
    comp = 0.0
    for v in vals:
        p = v / Z
        comp += p * math.log(p)
    return float(-comp)


def run_complexity(
    unit: str,
    ae_paths: List[str],
    k_mode: str,
    k_fixed: Optional[int],
    k_per_instance_path: Optional[str],
    kx_span_paths: Optional[List[str]],
    kx_agg: str,
    kx_rounding: str,
    kx_score_threshold: Optional[float],
    score_key: str,
    score_filter: str,
) -> Dict[str, Any]:
    assert unit in ("highlight","token-pair","span-pair")
    assert score_filter in ("all","only_positive")

    k_map: Dict[str, int] = {}

    if k_mode == "fixed":
        if k_fixed is None or k_fixed < 1:
            raise ValueError("must be a positive integer")
    elif k_mode == "per-instance-file":
        if not k_per_instance_path:
            raise ValueError("required for k-mode=per-instance-file")
        k_map = _load_k_per_instance(k_per_instance_path)
    elif k_mode in ("from-span","from-span-avg"):
        if not kx_span_paths:
            raise ValueError("required for k-mode from-span/from-span-avg")
        acc = _kx_from_span_jsonls(kx_span_paths, score_key=score_key, score_threshold=kx_score_threshold)

        for idx, counts in acc.items():
            if not counts:
                continue
            v = counts[0] if len(counts) == 1 else _aggregate(counts, how=kx_agg)
            k_map[idx] = max(0, _round_float(v, how=kx_rounding))
    else:
        raise ValueError(f"Unsupported --k-mode: {k_mode}")


    n_total = 0
    n_used = 0
    n_skipped_no_k = 0
    n_skipped_no_scores = 0
    inst_scores: List[float] = []

    for rec in _iter_jsonl(ae_paths):
        n_total += 1
        idx = _get_idx(rec)

        scores = _scores_from_record(rec, unit=unit, score_key=score_key)
        if not scores:
            n_skipped_no_scores += 1
            continue


        if k_mode == "fixed":
            kx = int(k_fixed)
        else:
            if idx is None or idx not in k_map:
                n_skipped_no_k += 1
                continue
            kx = int(k_map[idx])

        if kx <= 0:
            n_skipped_no_k += 1
            continue

        c = _complexity_topk(scores, k=kx, mode=score_filter)
        inst_scores.append(c)
        n_used += 1

    CLE = float(mean(inst_scores)) if inst_scores else 0.0
    out = {
        "unit": unit,
        "score_filter": score_filter,
        "k_mode": k_mode,
        "k_fixed": k_fixed if k_mode == "fixed" else None,
        "n_total_records": n_total,
        "n_used": n_used,
        "n_skipped_no_k": n_skipped_no_k,
        "n_skipped_no_scores": n_skipped_no_scores,
        "CLE": CLE,
    }
    if k_mode in ("from-span","from-span-avg","per-instance-file"):
        out["k_source_size"] = len(k_map)
    return out

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("complexity_eval", description="Complexity")
    sub = p.add_subparsers(dest="cmd")

    pe = sub.add_parser("eval", help="Compute complexity score.")
    pe.add_argument("--unit", required=True, choices=["highlight","token-pair","span-pair"])
    pe.add_argument("--ae-paths", required=True, help="explanation path")
    pe.add_argument("--score-key", default="score")
    pe.add_argument("--score-filter", choices=["all","only_positive"], default="all")

    # k_x selection
    pe.add_argument("--k-mode", required=True, choices=["fixed","per-instance-file","from-span","from-span-avg"])
    pe.add_argument("--k-fixed", type=int, help="")
    pe.add_argument("--k-per-instance", help="produced by build_kx_from_spans.py")

    pe.add_argument("--kx-span-paths", help="span pair explanation files path.")
    pe.add_argument("--kx-agg", choices=["mean","median","max","min","sum"], default="mean",
                    help="when --kx-span-paths has multiple files.")
    pe.add_argument("--kx-rounding", choices=["round","floor","ceil"], default="round")
    pe.add_argument("--kx-score-threshold", type=float, default=None,
                    help="If set, count only span pairs with score > threshold when deriving k_x from spans.")

    pe.add_argument("--out", help="output result path")
    return p

def main(argv: Optional[List[str]] = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)

    if args.cmd == "eval":
        ae_paths = _normalize_paths_arg(args.ae_paths)
        if not ae_paths:
            raise ValueError("No explanation file")

        kx_span_paths = _normalize_paths_arg(args.kx_span_paths) if args.kx_span_paths else None

        res = run_complexity(
            unit=args.unit,
            ae_paths=ae_paths,
            k_mode=args.k_mode,
            k_fixed=args.k_fixed,
            k_per_instance_path=args.k_per_instance,
            kx_span_paths=kx_span_paths,
            kx_agg=args.kx_agg,
            kx_rounding=args.kx_rounding,
            kx_score_threshold=args.kx_score_threshold,
            score_key=args.score_key,
            score_filter=args.score_filter,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
        return

    p.print_help()

if __name__ == "__main__":
    main()
