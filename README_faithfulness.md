##Quick start
```bash
1) Build dynamic thresholds (K=3) from span‑pair explanations 
python faithfulness_eval.py build-budgets   
--explanations-paths configs/span_pair_explanations_snli_paths_att.yml \
--top_k_span 3  \
--output data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl

2) Evaluate (examples)

Use BERT‑base‑uncased or BART‑base handlers in  config (should be replaced with the trained bert path). The CLI is model‑agnostic and uses the tokenizer to pick [MASK] vs. <mask>. 

Comprehensiveness (for example, token pairs)

python faithfulness_eval.py eval \
  --config_file configs/handler_snli_bert_base_uncased.yml \
  --unit token-pair \
  --metric comprehensiveness \
  --curve-mode label-change \
  --explanations-paths configs/token_pair_explanations_snli_paths_att.yml \
  --dynamic-threshold-file data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl \
  --top_k_span 3 \
  --save-details explain_interactions/results/comprehensiveness/snli/token_pair/auc_details.json


Comprehensiveness (for example, highlight explanations)

python faithfulness_eval.py eval \
  --config_file configs/handler_snli_bert_base_uncased.yml \
  --unit highlight \
  --metric comprehensiveness \
  --curve-mode label-change \
  --explanations-paths configs/highlight_explanations_snli_paths_att.yml \
  --dynamic-threshold-file data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl \
  --top_k_span 3 \
  --save-details explain_interactions/results/comprehensiveness/snli/highlight/auc_details.json


Sufficiency (for example, span pairs)

python faithfulness_eval.py eval \
  --config_file configs/handler_snli_bert_base_uncased.yml \
  --unit span-pair \
  --metric sufficiency \
  --curve-mode label-change \
  --explanations-paths configs/span_pair_explanations_snli_paths_att.yml \
  --dynamic-threshold-file data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl \
  --top_k_span 3 \
  --save-details explain_interactions/results/sufficiency/snli/span_pair/auc_details.json