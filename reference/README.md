# Reference results (Ita's runs on the same 100 images)
- `check_image/`: Ita's baseline and neg_guidance (λ 1.6) images of the first subset id, and `setup.json`
  (model settings, model snapshot, ConsistCompose code hashes). The setup check compares your setup with these.
- `<run>/extras/per_image.csv`: Ita's counter results. `summary.json` here comes from counter v7.2:
  its `main_metric` block is the OLD metric (outside only). Use `compare_extras.py` / `plot_lambda.py`:
  they compute the current metric (inside + outside) from per_image.csv. The counter rules of v7.2 and v7.3 are the same.
- `<run>/score.json`: MIG-Bench score (if it was ready when the kit was made).
- `alt_prompts/`: the C / D prompts of Ita's runs. test_kit.py checks that the kit makes exactly the same.
