# Code and tensor walkthrough

The new public entry points replace non-executable scaffolds without replacing
the research architecture. Historical filenames are retained for compatibility.

1. `examples/make_dummy_data.py`: seeded fictional patient features, outcomes,
   variable-length pathology bags and a matching JSON configuration.
2. `datasets/dataset.py`: ID joins, feature validation, training-only imputation
   and scaling. `surv_fullbag_collate_fn` in the historical dataset pads pathology
   bags and returns True for valid patches, False for padding.
3. `models/bicrosssurv.py`: alias of the actual research model. No wrapper layers
   change parameter names in the checkpoint.
4. `models/mmap_dualpath_v2_fullbag_surv.py`: clinical scalar tokenizers and
   morphology group tokenizers each project to D dimensions and add learned
   field embeddings. Pathology input [B,N,d_img] projects to [B,N,D]. Each
   bidirectional block uses both query directions, residual connections, layer
   normalization and feed-forward layers. A queries B means A remains the
   output sequence, informed by B as keys/values. Padding masks are inverted
   for PyTorch MultiheadAttention. Every bag must contain a valid patch.
5. Learned masked pooling yields five D-vectors, concatenated in checkpoint
   order: g_p (pathology alone), g_c2p (clinical queries pathology), g_p2c
   (pathology queries clinical), g_m2p (morphology queries pathology), g_p2m
   (pathology queries morphology). The MLP maps [B,5D] to [B] log-risk.
6. `models/losses.py`: negative Cox partial likelihood, averaged over observed
   events. The at-risk set for t_i includes t_j >= t_i. Breslow handles ties.
   Zero-event subsets are rejected. The historical cumsum loss is unchanged.
7. `train/train_bicrosssurv.py`: stratified 60/20/20 split, AdamW optimization,
   validation-based selection, frozen training median and one final test score.
   Full-subset risk sets are appropriate for this tiny example, not arbitrary
   minibatch approximations to the cohort likelihood.
8. `evaluation/evaluate_survival.py`: Harrell C, with negative risk passed as
   the predicted survival score. It evaluates only the requested split.

Docstrings and step comments explain the executable public path; historical
ablation/visualization scripts retain their original interfaces and comments.
The supplied scope is not a claim that every legacy line has been reannotated.
