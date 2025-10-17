#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional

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
                import yaml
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


def _count_for_record(rec: Json, score_key: str, score_threshold: Optional[float]) -> int:
    items = rec.get("generated_relation", []) or []
    if score_threshold is None:
        return int(len(items))
    c = 0
    for e in items:
        try:
            if float(e.get(score_key, 0.0)) > float(score_threshold):
                c += 1
        except Exception:
            pass
    return int(c)

def _aggregate(vals: List[int], agg: str) -> float:
    if not vals:
        return 0.0
    if agg == "mean":
        return float(mean(vals))
    if agg == "median":
        return float(median(vals))
    if agg == "max":
        return float(max(vals))
    if agg == "min":
        return float(min(vals))
    if agg == "sum":
        return float(sum(vals))
    raise ValueError(f"Unsupported agg: {agg}")

def _round(v: float, how: str) -> int:
    if how == "round":
        return int(round(v))
    if how == "floor":
        return int(math.floor(v))
    if how == "ceil":
        return int(math.ceil(v))
    raise ValueError(f"Unsupported rounding: {how}")

def build_kx(span_paths: List[str], score_key: str, score_threshold: Optional[float], agg: str, rounding: str) -> Dict[str, Any]:
    acc: Dict[str, List[int]] = {}
    for p in span_paths:
        local: Dict[str, int] = {}
        for rec in _iter_jsonl([p]):
            idx = _get_idx(rec)
            if not idx:
                continue
            c = _count_for_record(rec, score_key=score_key, score_threshold=score_threshold)
            local[idx] = c

        for idx, c in local.items():
            acc.setdefault(idx, []).append(c)

    per_instance: Dict[str, int] = {}
    raw_vals: List[float] = []
    for idx, counts in acc.items():
        v = _aggregate(counts, agg=agg)
        raw_vals.append(v)
        per_instance[idx] = _round(v, how=rounding)

    global_avg = float(mean(raw_vals)) if raw_vals else 0.0
    out = {
        "meta": {
            "n_files": len(span_paths),
            "agg": agg,
            "rounding": rounding,
            "score_threshold": score_threshold,
        },
        "per_instance": per_instance,
        "global_avg_k": global_avg,
    }
    return out

def main():
    ap = argparse.ArgumentParser("build_kx_from_spans", description="Build per-instance k_x from span-pair explanation files.")
    ap.add_argument("--span-paths", required=True, help="file path storing the span-pair explanations")
    ap.add_argument("--score-key", default="score", help="Score field in the explanation file.")
    ap.add_argument("--score-threshold", type=float, default=None, help="")
    ap.add_argument("--agg", choices=["mean","median","max","min","sum"], default="mean", help="Aggregate counts across files per instance.")
    ap.add_argument("--rounding", choices=["round","floor","ceil"], default="round", help="Round aggregated k_x to an integer.")
    ap.add_argument("--out", required=True, help="output file path")
    args = ap.parse_args()

    paths = _normalize_paths_arg(args.span_paths)
    if not paths:
        raise ValueError("No span JSONL paths found.")

    res = build_kx(
        span_paths=paths,
        score_key=args.score_key,
        score_threshold=args.score_threshold,
        agg=args.agg,
        rounding=args.rounding,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[build-kx] wrote {args.out}")
    print(f"[build-kx] instances with k_x: {len(res['per_instance'])}")
    print(f"[build-kx] global_avg_k (pre-round): {res['global_avg_k']:.3f}")

if __name__ == "__main__":
    main()
