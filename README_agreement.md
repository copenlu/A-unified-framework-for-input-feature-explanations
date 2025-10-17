# Agreement with Human Annotation Evaluation 

This module measures to what extent the generated explanations align with the golden human annotated explanations

```bash

export EXPL_INTR_HOME=<project absolute path>

0)extract golden explanations from the human annoatated file

python ./tools/build_gold_from_extended.py \
  --source /home/jpd459/pycharmprojects/diagnostic_evaluation/data/snli_extended.jsonl \
  --outdir /home/jpd459/pycharmprojects/diagnostic_evaluation/data/gold/snli \
  --derive-token-pairs-from-spans center \
  --make-manifests
  

1)Token‑level, highlight explanations vs. gold token highlights

python agreement_eval.py eval \
  --unit highlight \
  --level token \
  --ae-paths configs/highlight_explanations_snli_paths_att.yml \
  --gold-paths data/gold/snli/gold_token_highlights.jsonl \
  --gold-token-schema highlight_phrases_per_sentence

2)Token‑level, token pair explanations vs. gold token highlights from golden token pairs

python agreement_eval.py eval \
  --unit token-pair \
  --level token \
  --ae-paths configs/token_pair_explanations_snli_paths_att.yml \
  --gold-paths data/gold/snli/gold_token_highlights.jsonl \
  --gold-token-schema highlight_phrases_per_sentence

3)Token‑level, span pair explanations vs. gold token highlights from golden span pairs

python agreement_eval.py eval \
  --unit token-pair \
  --level token \
  --ae-paths configs/token_pair_explanations_snli_paths_att.yml \
  --gold-paths data/gold/snli/gold_token_highlights.jsonl \
  --gold-token-schema highlight_phrases_per_sentence

4)interaction-level, token pair explanations

python agreement_eval.py eval \
  --unit token-pair \
    --level interaction \
      --eval-mode ranking  \
       --interaction-match overlap \
        --ae-paths configs/token_pair_explanations_snli_paths_att.yml \
           --gold-paths data/gold/snli/gold_token_pairs.jsonl \
             --gold-pair-field generated_relation
             
interaction-level, span pair explanations


5)python agreement_eval.py eval \
  --unit span-pair \
    --level interaction \
      --eval-mode ranking  \
       --interaction-match overlap \
        --ae-paths configs/span_pair_explanations_snli_paths_att.yml \
           --gold-paths data/gold/snli/gold_span_pairs.jsonl \
             --gold-pair-field generated_relation