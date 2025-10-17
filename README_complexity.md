# Complexity Evaluation 

This module measures the complexity of the explanations using entropy of the attribution score list
```bash

export EXPL_INTR_HOME=<project absolute path>

1) record the number of span pairs per instance (as for fair comparison, the length of the attribution list across highlight, token pair and span pair should be the same;
and the number of span pair can only be derived after explanation generation, and cannot be specified.)

as in the supplied data dir, only the explanations from att are supplied, we can dirrectly count the span pair number per instance

python tools/build_kx_from_spans.py \
  --span-paths configs/span_pair_explanations_snli_paths_att.yml \
  --agg mean --rounding round \
  --out results/snli/per_instance_num_top_spans.json

given span pair explanations from different method, as said in the paper, we should average the span number per instance,
python tools/build_kx_from_spans.py \
  --span-paths configs/span_pair_explanations_snli_paths_ALL_METHODS.yml \
  --agg mean --rounding round \
  --out results/snli/per_instance_num_top_spans_avg_across_methods.json

and then specify the number of span pairs considered for complexity according to the average span pair number

2) complexity calculation:

complexity for highlight explanation:
python complexity_eval.py eval \
  --unit highlight \
  --ae-paths configs/highlight_explanations_snli_paths_att.yml \
  --k-mode per-instance-file \
  --k-per-instance results/snli/per_instance_num_top_spans.json \
  --score-filter all \
  --out results/snli/complexity/highlight_att_all.json


complexity for token pairs:
python complexity_eval.py eval \
  --unit token-pair \
  --ae-paths configs/token_pair_explanations_snli_paths_att.yml \
  --k-mode per-instance-file \
  --k-per-instance results/snli/per_instance_num_top_spans.json \
  --score-filter all \
  --out results/snli/complexity/token_pair_att_all.json

complexity for span pairs:
python complexity_eval.py eval \
  --unit span-pair \
  --ae-paths configs/span_pair_explanations_snli_paths_att.yml \
  --k-mode per-instance-file \
  --k-per-instance results/snli/per_instance_num_top_spans.json \
  --score-filter all \
  --out results/snli/complexity/span_att_all.json

we can switch the k-mode to specify the number of explanations considered, too.