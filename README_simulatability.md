# Simulatability Evaluation (BERT/BART, highlight / token‑pair / span‑pair)

This module measures how well an explanation alone allows a simulator (the *same* classifier on reduced input) to **simulate** the original decision.
```bash
0) divide the dataset for training the models. (note that, the explanations come from a small subset of the dataset, also, the base teacher model should have been trained before on the target dataset. )

python simulatability_eval.py build-splits \
  --highlight-paths configs/highlight_explanations_snli_paths_att.yml \
  --token-pair-paths configs/token_pair_explanations_snli_paths_att.yml \
  --span-pair-paths  configs/span_pair_explanations_snli_paths_att.yml \
  --mode intersection \
  --output data/sim/splits_snli_att.json


1)Produce prediction from teacher model 

python simulatability_eval.py distill-labels \
  --config_file configs/handler_snli_bert_base_uncased.yml \  # target model configuration file
  --splits data/sim/splits_snli_att.json \
  --text-source-paths configs/span_pair_explanations_snli_paths_att.yml \
  --output data/sim/teacher_labels_snli.jsonl

2) make inputs, without/with explanations, for the student models (AMO, student model will be trained without explanation guidance; AME, student model will be trained with explanation guidance)

AMO (no explanations):

python simulatability_eval.py make-input \
  --splits data/sim/splits/snli_intersection_ids.json \
  --split train \
  --paths configs/span_pair_explanations_snli_paths_att.yml \
  --labels data/sim/labels/teacher_labels_snli.jsonl \
  --expl-type span-pair \
  --present none \
  --budgets-file data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl \
  --top_k_span 3 \
  --output data/sim/snli_spanpair_AMO_train.jsonl

AME (with explanations), symbol insertion, for token pair explanation, for example:

python simulatability_eval_backup_new.py make-input \
  --splits data/sim/splits_snli_att.json \
  --split train \
  --paths configs/token_pair_explanations_snli_paths_att.yml \
  --labels data/sim/teacher_labels_snli.jsonl \
  --expl-type token-pair \
  --present symbol \
  --budgets-file data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl \
  --top_k_span 3 \
  --output data/sim/train_tokenpair_symbol.jsonl


AME (with explanations), symbol insertion, for span pair explanation, for example:
python simulatability_eval.py make-input \
  --splits data/sim/splits_snli_att.json \
  --split train \
  --paths configs/span_pair_explanations_snli_paths_att.yml \
  --labels data/sim/teacher_labels_snli.jsonl \
  --expl-type span-pair \
  --present symbol \
  --budgets-file data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl \
  --top_k_span 3 \
  --output data/sim/train_spanpair_symbol.jsonl

AME (with explanations), symbol insertion, for highlight explanation, for example:
python simulatability_eval.py make-input \
  --splits data/sim/splits_snli_att.json \
  --split train \
  --paths configs/highlight_explanations_snli_paths_att.yml \
  --labels data/sim/teacher_labels_snli.jsonl \
  --expl-type highlight \
  --present symbol \
  --budgets-file data/record_token_tokenpair_num_per_top_3_span_CorS_attention.jsonl \
  --top_k_span 3 \
  --output data/sim/train_token_symbol.jsonl
Repeat --split dev and --split test likewise to create the other files.
set --present text to append explanations in textual format after the input. 
  
  
3) Train the AM models

# AMO
python simulatability_eval.py train-hf \
  --model_name bert-base-uncased \
  --num_labels 3 \
  --train_jsonl data/sim/snli_spanpair_AMO_train.jsonl \
  --eval_jsonl  data/sim/snli_spanpair_AMO_dev.jsonl \
  --output_dir models/snli_spanpair_AMO

# AME (span pair, e.g)
python simulatability_eval.py train-hf \
  --model_name bert-base-uncased \
  --num_labels 3 \
  --train_jsonl data/sim/train_spanpair_symbol.jsonl \
  --eval_jsonl  data/sim/dev_spanpair_symbol.jsonl \
  --output_dir models/snli_spanpair_AME
 
python simulatability_eval.py train-hf \
  --model_name bert-base-uncased \
  --num_labels 3 \
  --train_jsonl data/sim/train_tokenpair_symbol.jsonl \
  --eval_jsonl  data/sim/dev_tokenpair_symbol.jsonl \
  --output_dir models/snli_tokenpair_AME

python simulatability_eval.py train-hf \
  --model_name bert-base-uncased \
  --num_labels 3 \
  --train_jsonl data/sim/train_token_symbol.jsonl \
  --eval_jsonl  data/sim/dev_token_symbol.jsonl \
  --output_dir models/snli_highlight_AME
  
4) simulatability  (examples) (note that, as the examples are almost with the same lable, because they are from a small set of the dataset, the f1 are all 1.0 for this)
python simulatability_eval.py eval \
  --model_dir models/snli_spanpair_AMO \
  --data_jsonl data/sim/snli_spanpair_AMO_test.jsonl

python simulatability_eval.py eval \
  --model_dir models/snli_spanpair_AME \
  --data_jsonl data/sim/test_spanpair_symbol.jsonl 


python simulatability_eval.py eval \
  --model_dir models/snli_tokenpair_AME \
  --data_jsonl data/sim/test_tokenpair_symbol.jsonl 


python simulatability_eval.py eval \
  --model_dir models/snli_highlight_AME \
  --data_jsonl data/sim/test_higlight_symbol.jsonl 
  
# RSFE = F1(AME) - F1(AMO)
python simulatability_eval.py compare \
  --model_dir_ame models/snli_spanpair_AME \
  --model_dir_amo models/snli_spanpair_AMO \
  --data_jsonl data/sim/test_spanpair_symbol.jsonl 
