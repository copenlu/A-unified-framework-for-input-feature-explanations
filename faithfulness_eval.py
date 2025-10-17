#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import auc


from explain_interactions.utils import read_json_or_yml
from explain_interactions.registry import HANDLER_REGISTRY
from explain_interactions.handlers import Handler

from explain_interactions.datamodels import (
    HFInstance,
    Token, Phrase, TokenMap,
    InstanceOutput,
    InstanceWithGeneratedRelationForHighlight,
    InstanceWithGeneratedRelation,
)


def _tokenizer_name(tok: Any) -> str:

    if hasattr(tok, "name_or_path") and isinstance(tok.name_or_path, str):
        return tok.name_or_path
    if hasattr(tok, "name") and isinstance(tok.name, str):
        return tok.name
    return tok.__class__.__name__

def _is_roberta_like_name(name: str) -> bool:
    name = name.lower()
    return ("roberta" in name) or ("bart" in name)

def _mask_token_info(tokenizer: Any) -> Tuple[str, int]:
    if getattr(tokenizer, "mask_token", None) is not None and getattr(tokenizer, "mask_token_id", None) is not None:
        return tokenizer.mask_token, int(tokenizer.mask_token_id)


    name = _tokenizer_name(tokenizer)
    mask_token = "<mask>" if _is_roberta_like_name(name) else "[MASK]"


    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tok_id = tokenizer.convert_tokens_to_ids(mask_token)
        if tok_id is not None and tok_id != 0:
            return mask_token, int(tok_id)


    if hasattr(tokenizer, "vocab") and mask_token in tokenizer.vocab:
        return mask_token, int(tokenizer.vocab[mask_token])

    raise RuntimeError(
        f"Could not determine mask token id for tokenizer '{name}'. "
    )



import torch

def _get_predictor(handler_or_dict: Any):

    try:
        return next(iter(handler_or_dict.values()))
    except Exception:
        return handler_or_dict

def _ensure_long_tensor(x: Any) -> torch.Tensor:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.clone().to(dtype=torch.long, device="cpu")

    return torch.tensor(x, dtype=torch.long)


def load_handler(handler_params_: Dict) -> Handler:
    return HANDLER_REGISTRY[handler_params_["name"]].load(**handler_params_)

def load_explanations_highlight(path: str) -> List[InstanceWithGeneratedRelationForHighlight]:
    out: List[InstanceWithGeneratedRelationForHighlight] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            out.append(
                InstanceWithGeneratedRelationForHighlight(
                    idx=obj["idx"],
                    o_idx=obj.get("o_idx", obj["idx"]),
                    part1=obj["part1"],
                    part2=obj["part2"],
                    part1_with_explanation=obj.get("part1_with_explanation", obj["part1"]),
                    part2_with_explanation=obj.get("part2_with_explanation", obj["part2"]),
                    generated_relation_for_sent1=obj["generated_relation_for_sent1"],
                    generated_relation_for_sent2=obj["generated_relation_for_sent2"],
                    label_index=obj["label_index"],
                )
            )
    return out

def load_explanations_pair(path: str) -> List[InstanceWithGeneratedRelation]:
    out: List[InstanceWithGeneratedRelation] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            out.append(
                InstanceWithGeneratedRelation(
                    idx=obj["idx"],
                    o_idx=obj.get("o_idx", obj["idx"]),
                    part1=obj["part1"],
                    part2=obj["part2"],
                    part1_with_explanation=obj.get("part1_with_explanation", obj["part1"]),
                    part2_with_explanation=obj.get("part2_with_explanation", obj["part2"]),
                    label_index=obj["label_index"],
                    generated_relation=obj["generated_relation"],
                )
            )
    return out

def read_paths_from_yaml_or_json(path: str) -> List[str]:
    cfg = read_json_or_yml(path)
    paths = cfg["paths"]
    if isinstance(paths, list):
        return [str(p) for p in paths]
    return [p.strip() for p in str(paths).split(",") if p.strip()]

def load_dynamic_threshold(file_path: str, top_k_span: int) -> Dict[str, int]:
    field = f"num_total_num_of_tokens_from_two_top_{top_k_span}_expl"
    budgets: Dict[str, int] = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            idx = obj["idx"]
            if field in obj:
                budgets[idx] = int(obj[field])
    return budgets


def _count_masked(tokens: List[Token], mask_token: str) -> int:
    return sum(1 for t in tokens if t.text == mask_token)

def _mask_outside_boundaries(
    text_tokens: List[Token],
    input_ids: Any,
    token_map: TokenMap,
    keep_boundaries: List[Tuple[int, int]],
    replace_id: int,
    replace_token: str,
) -> Tuple[List[Token], torch.Tensor]:
    new_ids = _ensure_long_tensor(input_ids)
    new_tokens: List[Token] = []
    keep_mask = [False] * len(text_tokens)
    for s, e in keep_boundaries:
        for pos in range(max(0, s), min(len(text_tokens) - 1, e) + 1):
            keep_mask[pos] = True
    for token_index, tok in enumerate(text_tokens):
        if not keep_mask[token_index]:
            new_text = replace_token
            for sub_id in token_map[token_index]:
                new_ids[sub_id] = replace_id
        else:
            new_text = tok.text
        start_char = (new_tokens[-1].start_char_index + len(new_tokens[-1].text) + 1) if new_tokens else 0
        new_tokens.append(Token(text=new_text, start_char_index=start_char))
    return new_tokens, new_ids

def _mask_inside_boundaries(
    text_tokens: List[Token],
    input_ids: Any,
    token_map: TokenMap,
    mask_boundaries: List[Tuple[int, int]],
    replace_id: int,
    replace_token: str,
) -> Tuple[List[Token], torch.Tensor]:
    new_ids = _ensure_long_tensor(input_ids)
    new_tokens: List[Token] = []
    mask_mask = [False] * len(text_tokens)
    for s, e in mask_boundaries:
        for pos in range(max(0, s), min(len(text_tokens) - 1, e) + 1):
            mask_mask[pos] = True
    for token_index, tok in enumerate(text_tokens):
        new_text = replace_token if mask_mask[token_index] else tok.text
        if mask_mask[token_index]:
            for sub_id in token_map[token_index]:
                new_ids[sub_id] = replace_id
        start_char = (new_tokens[-1].start_char_index + len(new_tokens[-1].text) + 1) if new_tokens else 0
        new_tokens.append(Token(text=new_text, start_char_index=start_char))
    return new_tokens, new_ids

def _merge_overlapping(boundaries: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not boundaries:
        return []
    boundaries = sorted(boundaries, key=lambda x: x[0])
    merged = [boundaries[0]]
    for s, e in boundaries[1:]:
        cs, ce = merged[-1]
        if s > ce + 1:
            merged.append((s, e))
        else:
            merged[-1] = (min(cs, s), max(ce, e))
    return merged


def _predict_label_change(handler: Handler, instances) -> int:
    predictor = _get_predictor(handler)
    outputs: List[InstanceOutput] = predictor.predict(instances=instances)
    orig_idx = outputs[0].pred_class_index
    new_idx = outputs[1].pred_class_index
    return 0 if orig_idx == new_idx else 1

def _predict_conf_drop(handler: Handler, instances) -> float:
    predictor = _get_predictor(handler)
    outputs: List[InstanceOutput] = predictor.predict(instances=instances)
    orig_idx = outputs[0].pred_class_index
    return float(outputs[0].probs[orig_idx] - outputs[1].probs[orig_idx])


def _sorted_highlights(instance: InstanceWithGeneratedRelationForHighlight) -> List[Dict[str, Any]]:
    tuples: List[Tuple[int, Dict[str, Any]]] = []
    for e in instance.generated_relation_for_sent1:
        tuples.append((1, e))
    for e in instance.generated_relation_for_sent2:
        tuples.append((2, e))
    tuples = sorted(tuples, key=lambda x: float(x[1]["score"]), reverse=True)
    return [{"sent": s, **d} for (s, d) in tuples]

def _sorted_pairs(instance: InstanceWithGeneratedRelation) -> List[Dict[str, Any]]:
    return sorted(instance.generated_relation, key=lambda x: float(x["score"]), reverse=True)

def _phrase_boundary(phrase: Phrase) -> Tuple[int, int]:
    return int(phrase["start_token_index"]), int(phrase["end_token_index"])


def _max_highlights_to_match_budget(instance: InstanceWithGeneratedRelationForHighlight, budget_tokens: int) -> int:
    highlights = _sorted_highlights(instance)
    sent1_used = set(); sent2_used = set(); used = 0; k = 0
    for h in highlights:
        k += 1
        s = h["sent"]; st, en = _phrase_boundary(h["phrase"])
        target = sent1_used if s == 1 else sent2_used
        for i in range(st, en + 1):
            if i not in target:
                target.add(i); used += 1
        if used >= budget_tokens:
            return k
    return k

def _max_pairs_to_match_budget(instance: InstanceWithGeneratedRelation, budget_tokens: int) -> int:
    pairs = _sorted_pairs(instance)
    sent1_used = set(); sent2_used = set(); used = 0; k = 0
    for p in pairs:
        k += 1
        s1, e1 = _phrase_boundary(p["part1"]); s2, e2 = _phrase_boundary(p["part2"])
        for i in range(s1, e1 + 1):
            if i not in sent1_used:
                sent1_used.add(i); used += 1
        for j in range(s2, e2 + 1):
            if j not in sent2_used:
                sent2_used.add(j); used += 1
        if used >= budget_tokens:
            return k
    return k


def _tokenize_if_needed(handler: Handler, inst):
    predictor = _get_predictor(handler)
    tokenizer = predictor.tokenizer
    return tokenizer.tokenize_tx([inst])[0] if not hasattr(inst, "part1_tokens") else inst

def _build_variants_highlight(handler: Handler, inst: InstanceWithGeneratedRelationForHighlight,
                              k_units: int, mode: str):
    predictor = _get_predictor(handler)
    tokenizer = predictor.tokenizer
    mask_token, replace_id = _mask_token_info(tokenizer)
    tx = _tokenize_if_needed(handler, inst)

    highlights = _sorted_highlights(inst)[:k_units]
    s1_bounds = []; s2_bounds = []
    for h in highlights:
        s, ph = h["sent"], h["phrase"]
        b = _phrase_boundary(ph)
        (s1_bounds if s == 1 else s2_bounds).append(b)
    s1_bounds = _merge_overlapping(s1_bounds); s2_bounds = _merge_overlapping(s2_bounds)

    if mode == "delete":
        part1_tokens, ids = _mask_inside_boundaries(tx.part1_tokens,tx.input_ids,tx.part1_map, s1_bounds, replace_id, mask_token)
        part2_tokens, ids = _mask_inside_boundaries(tx.part2_tokens, ids,tx.part2_map, s2_bounds, replace_id, mask_token)
    else:
        part1_tokens, ids = _mask_outside_boundaries(tx.part1_tokens, tx.input_ids, tx.part1_map, s1_bounds, replace_id, mask_token)
        part2_tokens, ids = _mask_outside_boundaries(tx.part2_tokens, ids,tx.part2_map, s2_bounds, replace_id, mask_token)

    num_masked = _count_masked(part1_tokens, mask_token) + _count_masked(part2_tokens, mask_token)
    if mode == "keep":
        total = len(tx.part1_tokens) + len(tx.part2_tokens)
        x_value = total - num_masked
    else:
        x_value = num_masked

    token_type_ids = _ensure_long_tensor(getattr(tx, "token_type_ids", None))
    attention_mask = _ensure_long_tensor(getattr(tx, "attention_mask", None))

    pert = HFInstance(
        input_ids=ids,
        token_type_ids=token_type_ids,
        attention_mask=attention_mask,
        part1_map=tx.part1_map, part2_map=tx.part2_map,
        part1_tokens=part1_tokens, part2_tokens=part2_tokens,
        part1=" ".join([t.text for t in part1_tokens]),
        part2=" ".join([t.text for t in part2_tokens]),
        idx=tx.idx, label_index=tx.label_index,
    )
    return x_value, pert

def _build_variants_pair(handler: Handler, inst: InstanceWithGeneratedRelation,
                         k_units: int, mode: str):
    predictor = _get_predictor(handler)
    tokenizer = predictor.tokenizer
    mask_token, replace_id = _mask_token_info(tokenizer)
    tx = _tokenize_if_needed(handler, inst)
    pairs = _sorted_pairs(inst)[:k_units]

    s1_bounds = []; s2_bounds = []
    for p in pairs:
        s1_bounds.append(_phrase_boundary(p["part1"]))
        s2_bounds.append(_phrase_boundary(p["part2"]))
    s1_bounds = _merge_overlapping(s1_bounds); s2_bounds = _merge_overlapping(s2_bounds)

    if mode == "delete":
        part1_tokens, ids = _mask_inside_boundaries(tx.part1_tokens,tx.input_ids, tx.part1_map, s1_bounds, replace_id, mask_token)
        part2_tokens, ids = _mask_inside_boundaries(tx.part2_tokens, ids,tx.part2_map, s2_bounds, replace_id, mask_token)
    else:
        part1_tokens, ids = _mask_outside_boundaries(tx.part1_tokens, tx.input_ids, tx.part1_map, s1_bounds, replace_id, mask_token)
        part2_tokens, ids = _mask_outside_boundaries(tx.part2_tokens,ids,tx.part2_map, s2_bounds, replace_id, mask_token)

    num_masked = _count_masked(part1_tokens, mask_token) + _count_masked(part2_tokens, mask_token)
    if mode == "keep":
        total = len(tx.part1_tokens) + len(tx.part2_tokens)
        x_value = total - num_masked
    else:
        x_value = num_masked

    token_type_ids = _ensure_long_tensor(getattr(tx, "token_type_ids", None))
    attention_mask = _ensure_long_tensor(getattr(tx, "attention_mask", None))

    pert = HFInstance(
        input_ids=ids,
        token_type_ids=token_type_ids,
        attention_mask=attention_mask,
        part1_map=tx.part1_map, part2_map=tx.part2_map,
        part1_tokens=part1_tokens, part2_tokens=part2_tokens,
        part1=" ".join([t.text for t in part1_tokens]),
        part2=" ".join([t.text for t in part2_tokens]),
        idx=tx.idx, label_index=tx.label_index,
    )
    return x_value, pert


def _auc_for_instance(handler: Handler, inst, unit: str, metric: str,
                      budget_tokens: Optional[int], max_units_span: Optional[int],
                      mode: str, curve_mode: str) -> Optional[float]:
    x_vals: List[float] = []; y_vals: List[float] = []

    if unit == "highlight":
        K = _max_highlights_to_match_budget(inst, budget_tokens) if budget_tokens is not None else len(_sorted_highlights(inst))
        build_fn = _build_variants_highlight
    else:
        K = _max_pairs_to_match_budget(inst, budget_tokens) if budget_tokens is not None else len(_sorted_pairs(inst))
        if (unit == "span-pair") and (max_units_span is not None):
            K = min(K, max_units_span)
        build_fn = _build_variants_pair

    if K <= 0:
        return None

    for k in range(1, K + 1):
        x, pert = build_fn(handler, inst, k, mode)
        if curve_mode == "label-change":
            y = _predict_label_change(handler, [inst, pert])
        else:
            y = _predict_conf_drop(handler, [inst, pert])
        x_vals.append(float(x)); y_vals.append(float(y))

    if len(x_vals) < 2:
        x_vals = [0.0] + x_vals; y_vals = [0.0] + y_vals
    return float(auc(x_vals, y_vals))

def _run_eval(args: argparse.Namespace) -> None: #main function
    all_cfg = read_json_or_yml(args.config_file)
    handlers: Dict[str, Handler] = {k: load_handler(v) for k, v in all_cfg["handlers"].items()}
    handler = handlers[list(handlers.keys())[0]]

    files: List[str] = []
    for p in args.explanations_file or []:
        files.append(p)
    if args.explanations_paths:
        files.extend(read_paths_from_yaml_or_json(args.explanations_paths))
    if not files:
        raise ValueError("explanation path missing, explanations-file or explanations-paths needed")

    instances: List[Any] = []
    for p in files:
        if args.unit == "highlight":
            instances.extend(load_explanations_highlight(p))
        else:
            instances.extend(load_explanations_pair(p))

    budgets: Dict[str, int] = {}
    if args.dynamic_threshold_file:
        budgets = load_dynamic_threshold(args.dynamic_threshold_file, args.top_k_span)

    scores: List[float] = []; details: List[Dict[str, Any]] = []; skipped = 0
    for inst in instances:
        budget_tokens = budgets.get(inst.idx) if budgets else None
        max_units_span = args.top_k_span if (args.unit == "span-pair" and args.use_top_k_span_cap) else None
        mode = "delete" if args.metric == "comprehensiveness" else "keep"
        auc_score = _auc_for_instance(
            handler=handler,
            inst=inst,
            unit=args.unit,
            metric=args.metric,
            budget_tokens=budget_tokens,
            max_units_span=max_units_span,
            mode=mode,
            curve_mode=args.curve_mode,
        )
        if auc_score is None:
            skipped += 1
            continue
        scores.append(auc_score)
        if args.save_details:
            details.append({"idx": inst.idx, "auc": auc_score})

    if not scores:
        print("No valid instances.");  return
    dataset_auc = float(np.mean(scores))
    # print(f"Dataset AUC ({args.metric}, {args.unit}): {dataset_auc:.6f}")
    # print(f"N={len(scores)}, skipped={skipped}")
    if args.save_details:
        from pathlib import Path as _Path
        _Path(args.save_details).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_details, "w", encoding="utf-8") as f:
            json.dump({"dataset_auc": dataset_auc, "count": len(scores), "skipped": skipped, "details": details}, f, indent=2, ensure_ascii=False)


def _iter_paths_from_yaml_or_json(path: str) -> Iterable[str]:
    cfg = read_json_or_yml(path)
    paths = cfg["paths"]
    if isinstance(paths, list):
        for p in paths:
            yield str(p).strip()
    else:
        for p in str(paths).split(","):
            p = p.strip()
            if p:
                yield p

def _iter_instances(files: List[str]):
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                yield obj

def _count_union_tokens_topk_spanpairs(inst: Dict[str, Any], top_k: int, score_key: str="score") -> int:
    pairs = inst.get("generated_relation", [])
    if not isinstance(pairs, list) or len(pairs) == 0:
        return 0
    try:
        pairs = sorted(pairs, key=lambda x: float(x.get(score_key, 0.0)), reverse=True)
    except Exception:
        pass
    if top_k > 0:
        pairs = pairs[:top_k]
    s1 = set(); s2 = set()
    for p in pairs:
        p1 = p.get("part1", {}); p2 = p.get("part2", {})
        s1_start = int(p1.get("start_token_index", 0)); s1_end = int(p1.get("end_token_index", -1))
        s2_start = int(p2.get("start_token_index", 0)); s2_end = int(p2.get("end_token_index", -1))
        if s1_end >= s1_start:
            for i in range(s1_start, s1_end + 1):
                s1.add(i)
        if s2_end >= s2_start:
            for j in range(s2_start, s2_end + 1):
                s2.add(j)
    return len(s1) + len(s2)

def _run_build_budgets(args: argparse.Namespace) -> None:
    files: List[str] = []
    for p in args.explanations_file or []:
        files.append(p)
    if args.explanations_paths:
        files.extend(read_paths_from_yaml_or_json(args.explanations_paths))
    if not files:
        raise ValueError("missing span pair explanations, from explanations-file or explanations-paths")

    field = f"num_total_num_of_tokens_from_two_top_{args.top_k_span}_expl"
    n_in, n_out = 0, 0
    with open(args.output, "w", encoding="utf-8") as out:
        for inst in _iter_instances(files):
            n_in += 1
            idx = inst.get("idx")
            if not idx:
                continue
            budget = _count_union_tokens_topk_spanpairs(inst, args.top_k_span, args.score_key)
            out.write(json.dumps({"idx": idx, field: int(budget)}, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"Wrote {n_out} records (from {n_in} inputs) to {args.output}")
    # print(f"Field name: {field}")

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="faithfulness_eval_handler",
        description="Faithfulness evaluation"
    )
    sub = parser.add_subparsers(dest="command")

    # eval
    pe = sub.add_parser("eval", help="comprehensiveness / sufficiency")
    pe.add_argument("--config_file", required=True, help="model configuration for BERT/BART classifier.")
    pe.add_argument("--explanations-file", action="append", help="json, explanation path")
    pe.add_argument("--explanations-paths", help="yaml or json for explanation path")
    pe.add_argument("--unit", required=True, choices=["highlight", "token-pair", "span-pair"], help="type")
    pe.add_argument("--metric", required=True, choices=["comprehensiveness", "sufficiency"], help="metric")
    pe.add_argument("--curve-mode", default="label-change", choices=["label-change", "conf-drop"], help="different way to measure label change")
    pe.add_argument("--dynamic-threshold-file", help="jsonl for storing per instance token number budget")
    pe.add_argument("--top_k_span", type=int, default=3, help="span pair number considered per instance")
    pe.add_argument("--use-top-k-span-cap", action="store_true", help="")
    pe.add_argument("--save-details", help="result path")

    # build-budgets
    pb = sub.add_parser("build-budgets", help="build the dynamic threshold from span pairs")
    pb.add_argument("--explanations-file", action="append", help="span pair explanation path")
    pb.add_argument("--explanations-paths", help="yaml or json for explanation path")
    pb.add_argument("--top_k_span", type=int, default=3, help="Top-K span pairs to use per instance.")
    pb.add_argument("--score_key", default="score", help="Field used to sort span pairs.")
    pb.add_argument("--output", required=True, help="Output path.")

    return parser

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "build-budgets":
        _run_build_budgets(args)
        return

    if args.command == "eval" or args.command is None:
        _run_eval(args)
        return

if __name__ == "__main__":
    main()
