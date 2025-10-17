#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
import random
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from explain_interactions.utils import read_json_or_yml
from explain_interactions.registry import HANDLER_REGISTRY
from explain_interactions.handlers import Handler
from explain_interactions.datamodels import HFInstance, InstanceOutput

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

@dataclass
class RawInstance:
    idx: str
    part1: str
    part2: str
    label_index: int = -1

Json = Dict[str, Any]

REPLACE_TOKEN_BERT = "[MASK]"
REPLACE_TOKEN_RB   = "<mask>"  # BART


def _load_handler(hparams: Dict) -> Handler:
    return HANDLER_REGISTRY[hparams["name"]].load(**hparams)

def _rng(seed: int):
    rnd = random.Random(seed)
    return rnd

def _read_paths(paths_config: Optional[str]) -> List[str]:
    if not paths_config:
        return []
    cfg = read_json_or_yml(paths_config)
    paths: List[str] = cfg["paths"] if isinstance(cfg["paths"], list) else str(cfg["paths"]).split(",")
    return [str(p).strip() for p in paths if str(p).strip()]


def _ids_from_paths(paths: List[str]) -> List[str]:
    seen=set()
    out=[]
    for obj in _iter_expl_lines(paths):
        idx=obj.get("idx")
        if idx and idx not in seen:
            seen.add(idx); out.append(idx)
    return out

def _split_ids(ids: List[str], ratios: Tuple[float,float,float], seed: int) -> Dict[str, List[str]]:
    rtrain, rdev, rtest = ratios
    tot = len(ids)
    ntrain = int(round(tot * rtrain))
    ndev   = int(round(tot * rdev))
    ntest  = tot - ntrain - ndev
    rnd = _rng(seed); rnd.shuffle(ids)
    return {
        "train": ids[:ntrain],
        "dev"  : ids[ntrain:ntrain+ndev],
        "test" : ids[ntrain+ndev:]
    }

def _mask_token_from_tokenizer_name(tok_name: str) -> str:
    name = tok_name.lower()
    return REPLACE_TOKEN_RB if ("roberta" in name or "bart" in name) else REPLACE_TOKEN_BERT


def cmd_build_splits(args: argparse.Namespace) -> None:
    paths_high = _read_paths(args.highlight_paths)
    paths_tokp = _read_paths(args.token_pair_paths)
    paths_span = _read_paths(args.span_pair_paths)

    if not (paths_high or paths_tokp or paths_span):
        raise ValueError("Provide at least one of: --highlight-paths, --token-pair-paths, --span-pair-paths")

    # Build sets
    sets = []
    if paths_high:
        sets.append(set(_ids_from_paths(paths_high)))
    if paths_tokp:
        sets.append(set(_ids_from_paths(paths_tokp)))
    if paths_span:
        sets.append(set(_ids_from_paths(paths_span)))

    if args.mode == "intersection":
        ids = list(set.intersection(*sets))
    else:
        ids = list(set.union(*sets))

    if args.min_explanations > 0:
        if args.filter_on_type:
            which = args.filter_on_type
            paths = {"highlight": paths_high, "token-pair": paths_tokp, "span-pair": paths_span}[which]
            counts: Dict[str,int] = {}
            for obj in _iter_expl_lines(paths):
                idx=obj.get("idx")
                if not idx: continue
                if which=="highlight":
                    n = len(obj.get("generated_relation_for_sent1",[])) + len(obj.get("generated_relation_for_sent2",[]))
                else:
                    n = len(obj.get("generated_relation",[]))
                counts[idx]=n
            ids = [i for i in ids if counts.get(i,0) >= args.min_explanations]

    if len(ids) == 0:
        raise ValueError("No ids left after filtering. Relax filters or switch --mode.")

    # Split
    splits = _split_ids(ids, (args.train_ratio, args.dev_ratio, args.test_ratio), args.seed)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "counts": {k:len(v) for k,v in splits.items()}, "splits": splits}, f, indent=2)
    print(f"[build-splits] wrote {out} → { {k:len(v) for k,v in splits.items()} }")


def _normalize_paths_arg(arg):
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
    raise TypeError(f"Unsupported --text-source-paths type: {type(arg)}")

def _iter_expl_lines(paths_any_type):
    for p in _normalize_paths_arg(paths_any_type):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue

def _collect_instances_for_ids(paths_any_type, wanted_ids):
    id2 = {o["idx"]: o for o in _iter_expl_lines(paths_any_type) if o.get("idx")}
    out = []
    for _id in wanted_ids:
        obj = id2.get(_id)
        if not obj:
            continue
        out.append(RawInstance(
            idx=obj["idx"],
            part1=obj.get("part1", ""),
            part2=obj.get("part2", ""),
            label_index=int(obj.get("label_index", -1)),
        ))
    return out

def _maybe_tokenize(instances, tokenizer):
    if not instances:
        return []
    if isinstance(instances[0], dict):
        instances = [
            RawInstance(
                idx=i.get("idx", ""),
                part1=i.get("part1", ""),
                part2=i.get("part2", ""),
                label_index=int(i.get("label_index", -1)),
            ) for i in instances
        ]
    if hasattr(instances[0], "input_ids"):
        return instances
    return tokenizer.tokenize_tx(instances)

def _get_predictor(handler_or_dict):
    try:
        return next(iter(handler_or_dict.values()))
    except AttributeError:
        return handler_or_dict

def cmd_distill_labels(args):
    handlers = {k: _load_handler(v) for k, v in read_json_or_yml(args.config_file)["handlers"].items()}
    handler = handlers[list(handlers.keys())[0]]
    predictor = _get_predictor(handler)

    splits_json = json.load(open(args.splits, "r", encoding="utf-8"))
    splits = splits_json["splits"] if "splits" in splits_json else splits_json
    all_ids = set(splits.get("train", [])) | set(splits.get("dev", [])) | set(splits.get("test", []))

    raw_instances = _collect_instances_for_ids(args.text_source_paths, all_ids)
    if len(raw_instances) == 0:
        raise ValueError("No instances collected. Make sure --text-source-paths covers the ids in --splits.")

    tx_instances = _maybe_tokenize(raw_instances, predictor.tokenizer)

    outputs: List[InstanceOutput] = predictor.predict(instances=tx_instances)

    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as out:
        for inst, oi in zip(raw_instances, outputs):
            probs = oi.probs.tolist() if hasattr(oi.probs, "tolist") else list(oi.probs)
            rec = {
                "idx": inst.idx,
                "teacher_pred_index": int(oi.pred_class_index),
                "teacher_pred_label": getattr(oi, "pred_class_label", str(oi.pred_class_index)),
                "teacher_probs": [float(x) for x in probs],
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[distill-labels] wrote {outp} for N={len(outputs)}")

def _load_teacher_labels(path: str) -> Dict[str, int]:
    m={}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            o=json.loads(line)
            if "idx" in o and "teacher_pred_index" in o:
                m[o["idx"]] = int(o["teacher_pred_index"])
    return m

def _load_dynamic_budgets(file_path: str, top_k_span: int) -> Dict[str, int]:
    field = f"num_total_num_of_tokens_from_two_top_{top_k_span}_expl"
    budgets: Dict[str, int] = {}
    if not file_path:
        return budgets
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            o=json.loads(line); i=o.get("idx")
            if i and (field in o):
                budgets[i] = int(o[field])
    return budgets

def _select_units_highlight(rec: Json, budget_tokens: Optional[int], top_k: Optional[int]) -> List[Tuple[int, Dict]]:
    units: List[Tuple[int,Dict]]=[]
    for e in rec.get("generated_relation_for_sent1", []): units.append((1,e))
    for e in rec.get("generated_relation_for_sent2", []): units.append((2,e))
    units = sorted(units, key=lambda x: float(x[1].get("score", 0.0)), reverse=True)
    if budget_tokens is None and top_k is not None:
        return units[:top_k]

    # dynamic budget in tokens
    s1_used=set(); s2_used=set(); used=0; out=[]
    for s, e in units:
        st=int(e["phrase"]["start_token_index"]); en=int(e["phrase"]["end_token_index"])
        if s==1:
            for i in range(st,en+1):
                if i not in s1_used: s1_used.add(i); used+=1
        else:
            for j in range(st,en+1):
                if j not in s2_used: s2_used.add(j); used+=1
        out.append((s,e))
        if budget_tokens is not None and used>=budget_tokens:
            return out
    return out

def _select_units_pair(rec: Json, budget_tokens: Optional[int], top_k: Optional[int]) -> List[Dict]:
    pairs = sorted(rec.get("generated_relation", []), key=lambda x: float(x.get("score", 0.0)), reverse=True)
    if budget_tokens is None and top_k is not None:
        return pairs[:top_k]

    s1_used=set(); s2_used=set(); used=0; out=[]
    for p in pairs:
        st1=int(p["part1"]["start_token_index"]); en1=int(p["part1"]["end_token_index"])
        st2=int(p["part2"]["start_token_index"]); en2=int(p["part2"]["end_token_index"])
        for i in range(st1,en1+1):
            if i not in s1_used: s1_used.add(i); used+=1
        for j in range(st2,en2+1):
            if j not in s2_used: s2_used.add(j); used+=1
        out.append(p)
        if budget_tokens is not None and used>=budget_tokens:
            return out
    return out


def _slice_text_by_token_indices(sentence: str, s: int, e: int) -> str:
    toks = sentence.split()
    if s < 0 or e >= len(toks) or s > e:
        return ""
    return " ".join(toks[s:e+1])


def _inject_symbols(sentence: str,
                    spans_with_ranks: List[Tuple[int,int,int]]) -> str:
    toks = sentence.split()
    if not toks or not spans_with_ranks:
        return sentence

    starts: Dict[int, List[int]] = {}
    ends:   Dict[int, List[int]] = {}
    for s, e, r in spans_with_ranks:
        if s < 0 or e >= len(toks) or s > e:
            continue
        starts.setdefault(s, []).append(r)
        ends.setdefault(e, []).append(r)

    out_tokens: List[str] = []
    for i, w in enumerate(toks):
        prefix = "<" * len(starts.get(i, []))
        suffix = "".join(f">{{{r}}}" for r in sorted(ends.get(i, []), reverse=True))
        out_tokens.append(f"{prefix}{w}{suffix}")
    return " ".join(out_tokens)

def _format_symbol_highlight(p1: str, p2: str, units: List[Tuple[int,Dict]]) -> Tuple[str,str]:
    ranked = list(enumerate(units, start=1))
    s1_spans: List[Tuple[int,int,int]] = []
    s2_spans: List[Tuple[int,int,int]] = []
    for rank, (sid, e) in ranked:
        st = int(e["phrase"]["start_token_index"])
        en = int(e["phrase"]["end_token_index"])
        (s1_spans if sid == 1 else s2_spans).append((st, en, rank))
    return _inject_symbols(p1, s1_spans), _inject_symbols(p2, s2_spans)


def _format_symbol_pair(p1: str, p2: str, pairs: List[Dict]) -> Tuple[str,str]:
    s1_spans: List[Tuple[int,int,int]] = []
    s2_spans: List[Tuple[int,int,int]] = []
    for k, pair in enumerate(pairs, start=1):
        st1 = int(pair["part1"]["start_token_index"]); en1 = int(pair["part1"]["end_token_index"])
        st2 = int(pair["part2"]["start_token_index"]); en2 = int(pair["part2"]["end_token_index"])
        s1_spans.append((st1, en1, k))
        s2_spans.append((st2, en2, k))
    return _inject_symbols(p1, s1_spans), _inject_symbols(p2, s2_spans)


def _format_text_highlight(units: List[Tuple[int,Dict]], p1: str, p2: str) -> str:
    items: List[str] = []
    for sid, e in units:
        t = e["phrase"].get("text")
        if not t:
            st=int(e["phrase"]["start_token_index"]); en=int(e["phrase"]["end_token_index"])
            t = _slice_text_by_token_indices(p1 if sid==1 else p2, st, en)
        prefix = "P:" if sid==1 else "H:"
        if t:
            items.append(f"{prefix} {t}")
    return " [EXPL] " + "; ".join(items)


def _format_text_pair(pairs: List[Dict], p1: str, p2: str) -> str:

    xs=[]
    for p in pairs:
        t1 = p["part1"].get("text")
        t2 = p["part2"].get("text")
        if not t1:
            st1=int(p["part1"]["start_token_index"]); en1=int(p["part1"]["end_token_index"])
            t1 = _slice_text_by_token_indices(p1, st1, en1)
        if not t2:
            st2=int(p["part2"]["start_token_index"]); en2=int(p["part2"]["end_token_index"])
            t2 = _slice_text_by_token_indices(p2, st2, en2)
        if t1 or t2:
            xs.append(f"({t1}, {t2})")
    return " [EXPL] " + "; ".join(xs)


def cmd_make_input(args: argparse.Namespace) -> None:
    splits = json.load(open(args.splits, "r", encoding="utf-8"))["splits"]
    ids = splits[args.split]

    paths = _read_paths(args.paths)
    id2rec: Dict[str, Json] = {}
    for obj in _iter_expl_lines(paths):
        if obj.get("idx"):
            id2rec[obj["idx"]] = obj


    yprime = _load_teacher_labels(args.labels)


    budgets = _load_dynamic_budgets(args.budgets_file, args.top_k_span) if args.dynamic_k else {}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_in, n_out = 0, 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i in ids:
            n_in += 1
            rec = id2rec.get(i)
            if not rec:
                continue
            p1 = rec.get("part1",""); p2 = rec.get("part2","")
            label = yprime.get(i)
            if label is None:
                continue

            budget_tokens = budgets.get(i) if budgets else None

            if args.expl_type == "highlight":
                units = _select_units_highlight(rec, budget_tokens, args.top_k)
                if args.present == "symbol":
                    p1m, p2m = _format_symbol_highlight(p1, p2, units)
                    text = p1m + " [SEP] " + p2m
                elif args.present == "text":
                    text = p1 + " [SEP] " + p2 + _format_text_highlight(units, p1, p2)
                else:
                    text = p1 + " [SEP] " + p2

            else:  # token-pair or span-pair
                pairs = _select_units_pair(rec, budget_tokens, args.top_k)
                if args.present == "symbol":
                    p1m, p2m = _format_symbol_pair(p1, p2, pairs)
                    text = p1m + " [SEP] " + p2m
                elif args.present == "text":
                    text = p1 + " [SEP] " + p2 + _format_text_pair(pairs, p1, p2)
                else:
                    text = p1 + " [SEP] " + p2

            f.write(json.dumps({"idx": i, "text": text, "label": label}, ensure_ascii=False) + "\n")
            n_out += 1

    print(f"[make-input] wrote {n_out}/{n_in} to {out_path}")


class JsonlClsDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int):
        self.rows=[]
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                o=json.loads(line)
                self.rows.append((o["text"], int(o["label"])))
        self.tok=tokenizer
        self.max_len=max_len
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        x,y = self.rows[i]
        enc = self.tok(x, padding="max_length", truncation=True, max_length=self.max_len)
        enc["labels"]=y
        return {k: torch.tensor(v) for k,v in enc.items()}


def cmd_train_hf(args: argparse.Namespace) -> None:
    from sklearn.metrics import f1_score
    import numpy as np

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=args.num_labels)

    train_ds = JsonlClsDataset(args.train_jsonl, tok, args.max_length)
    eval_ds  = JsonlClsDataset(args.eval_jsonl, tok, args.max_length)

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    def compute_metrics(eval_pred):
        if isinstance(eval_pred, tuple):
            logits, labels = eval_pred
        else:
            logits, labels = eval_pred.predictions, eval_pred.label_ids
        preds = np.argmax(logits, axis=-1)
        return {"f1": float(f1_score(labels, preds, average="macro"))}

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to=[],
        seed=args.seed,
        fp16=args.fp16,
        logging_steps=50,
    )

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds, compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[train-hf] saved model to {out_dir}")


def _load_jsonl_preds(model_dir: str, data_jsonl: str, max_length: int) -> List[Tuple[str,int,int]]:
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    ds = JsonlClsDataset(data_jsonl, tok, max_length)
    collate=[]
    model.eval()
    y_true=[]; y_pred=[]; ids=[]
    with torch.no_grad():
        for x, y in ds.rows:
            enc=tok(x, return_tensors="pt", truncation=True, padding="max_length", max_length=max_length)
            logits = model(**{k:v for k,v in enc.items()}).logits
            pred = int(logits.argmax(dim=-1).item())
            y_true.append(y); y_pred.append(pred); ids.append(None)
    return list(zip(ids, y_true, y_pred))

def _f1_from_preds(y_true: List[int], y_pred: List[int]) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro"))

def cmd_eval(args: argparse.Namespace) -> None:
    rows=[]
    with open(args.data_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            o=json.loads(line); rows.append((o["idx"], int(o["label"]), o["text"]))
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    y_true=[]; y_pred=[]; ids=[]
    model.eval()
    with torch.no_grad():
        for idx, y, x in rows:
            enc=tok(x, return_tensors="pt", truncation=True, padding="max_length", max_length=args.max_length)
            logits = model(**{k:v for k,v in enc.items()}).logits
            pred = int(logits.argmax(dim=-1).item())
            y_true.append(y); y_pred.append(pred); ids.append(idx)
    f1 = _f1_from_preds(y_true, y_pred)
    print(json.dumps({"f1": f1, "n": len(y_true)}, indent=2))

def cmd_compare(args: argparse.Namespace) -> None:
    def _f1(model_dir):
        rows=[]
        with open(args.data_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                o=json.loads(line); rows.append((int(o["label"]), o["text"]))
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        y_true=[]; y_pred=[]
        model.eval()
        with torch.no_grad():
            for y, x in rows:
                enc=tok(x, return_tensors="pt", truncation=True, padding="max_length", max_length=args.max_length)
                logits = model(**{k:v for k,v in enc.items()}).logits
                pred = int(logits.argmax(dim=-1).item())
                y_true.append(y); y_pred.append(pred)
        return _f1_from_preds(y_true, y_pred)
    f1_ame = _f1(args.model_dir_ame)
    f1_amo = _f1(args.model_dir_amo)
    print(json.dumps({"F1_AME": f1_ame, "F1_AMO": f1_amo, "RSFE": f1_ame - f1_amo}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("sim_pipeline")
    sub = p.add_subparsers(dest="cmd")

    # build-splits
    sp = sub.add_parser("build-splits", help="construct the train/dev/test splits based on the instances with explanations")
    sp.add_argument("--highlight-paths", help="file path for highlight explanations")
    sp.add_argument("--token-pair-paths", help="file path for token pairs")
    sp.add_argument("--span-pair-paths",help="file path for span pairs")
    sp.add_argument("--mode", choices=["intersection","union"], default="intersection",
                    help="making sure the instances with all three types of explanations")
    sp.add_argument("--min-explanations", type=int, default=0, help="")
    sp.add_argument("--filter-on-type", choices=["highlight","token-pair","span-pair"])
    sp.add_argument("--train-ratio", type=float, default=0.8)
    sp.add_argument("--dev-ratio",   type=float, default=0.1)
    sp.add_argument("--test-ratio",  type=float, default=0.1)
    sp.add_argument("--seed",  type=int, default=13)
    sp.add_argument("--output", required=True)


    sp = sub.add_parser("distill-labels", help="Run teacher model to generate predictions for all instances")
    sp.add_argument("--config_file", required=True, help="configuration file for the teacher model.")
    sp.add_argument("--splits", required=True, help="")
    sp.add_argument("--text-source-paths", required=True, help="file path, containing the instance ids within the split")
    sp.add_argument("--output", required=True, help="file path to save the teacher emitted labels")


    sp = sub.add_parser("make-input", help="Build datasets for training two student models, AMO (no expalnations as guidance) & AME (with expalnations as guidance).")
    sp.add_argument("--splits", required=True, help="build-splits json")
    sp.add_argument("--split", choices=["train","dev","test"], required=True)
    sp.add_argument("--paths", required=True, help="explanation file path(s)")
    sp.add_argument("--labels", required=True, help="teacher model labels jsonl")
    sp.add_argument("--expl-type", choices=["highlight","token-pair","span-pair"], required=True)
    sp.add_argument("--present", choices=["none","symbol","text"], required=True, help="AMO uses none; AME uses symbol insertion or appeneded text.")
    sp.add_argument("--dynamic-k", action="store_true", help="")
    sp.add_argument("--budgets-file", help="per-instance token budget file (from span pairs)")
    sp.add_argument("--top_k_span", type=int, default=3, help="")
    sp.add_argument("--top-k", type=int, help="")
    sp.add_argument("--output", required=True)


    sp = sub.add_parser("train-hf", help="Train a classifier")
    sp.add_argument("--model_name", default="bert-base-uncased", help="e.g., bert-base-uncased")
    sp.add_argument("--num_labels", type=int, default=3)
    sp.add_argument("--train_jsonl", required=True)
    sp.add_argument("--eval_jsonl", required=True)
    sp.add_argument("--output_dir", required=True)
    sp.add_argument("--max_length", type=int, default=256)
    sp.add_argument("--epochs", type=int, default=20)
    sp.add_argument("--batch_size", type=int, default=16)
    sp.add_argument("--lr", type=float, default=2e-5)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--fp16", action="store_true")


    sp = sub.add_parser("eval", help="evaluate model performance with the predicted label from teacher model")
    sp.add_argument("--model_dir", required=True)
    sp.add_argument("--data_jsonl", required=True)
    sp.add_argument("--max_length", type=int, default=256)


    sp = sub.add_parser("compare", help="calculate perfomance margin")
    sp.add_argument("--model_dir_ame", required=True)
    sp.add_argument("--model_dir_amo", required=True)
    sp.add_argument("--data_jsonl", required=True)
    sp.add_argument("--max_length", type=int, default=256)

    return p

def main(argv: Optional[Sequence[str]] = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    if args.cmd == "build-splits":
        cmd_build_splits(args)
    elif args.cmd == "distill-labels":
        cmd_distill_labels(args)
    elif args.cmd == "make-input":
        if args.budgets_file: args.dynamic_k = True
        cmd_make_input(args)
    elif args.cmd == "train-hf":
        cmd_train_hf(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "compare":
        cmd_compare(args)
    else:
        p.print_help()

if __name__ == "__main__":
    main()
