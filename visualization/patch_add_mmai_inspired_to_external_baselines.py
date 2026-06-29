# -*- coding: utf-8 -*-
"""
Patch train_external_survival_baselines_5fold_ddp.py to add an MMAI-inspired baseline.

What this baseline means
------------------------
This is NOT the original npj Digital Medicine MMAI model, because the original
implementation/weights are not public. This is an MMAI-inspired pathology +
clinical fusion baseline:

    pathology full-bag patch features -> attention pooling -> pathology vector
    clinical variables                -> MLP               -> clinical vector
    pathology vector + clinical vector -> gated/concat fusion -> Cox risk head

It deliberately does NOT use cell morphology features, because the published MMAI
idea is mainly pathology + clinical multimodal learning.

Usage
-----
cd .
python patch_add_mmai_inspired_to_external_baselines.py

Then run:
CUDA_VISIBLE_DEVICES=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
torchrun --nproc_per_node=1 train_external_survival_baselines_5fold_ddp.py \
  --model_name mmai_inspired \
  --batch_size_per_gpu 4 \
  --use_amp
"""

from pathlib import Path

fp = Path("train_external_survival_baselines_5fold_ddp.py")
if not fp.exists():
    raise FileNotFoundError(f"Cannot find {fp.resolve()}")

text = fp.read_text()
backup = fp.with_suffix(".py.bak_before_mmai")
if not backup.exists():
    backup.write_text(text)

# -----------------------------------------------------------------------------
# 1. Add MMAIInspiredCox class before Training and evaluation section
# -----------------------------------------------------------------------------
class_code = r'''

class MMAIInspiredCox(nn.Module):
    """MMAI-inspired pathology + clinical Cox baseline.

    This is not the original MMAI implementation. It is a reproducible
    pathology-clinical fusion baseline inspired by the MMAI idea:
    digital pathology + clinical variables -> survival risk.

    Input used:
    - img_patches: patient-level full-bag pathology patch features
    - cli_feat: five clinical variables
    - cell_feat is ignored intentionally
    """
    def __init__(self, d_img=2048, d_cli=5, d_model=256, dropout=0.2):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.path_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout,
        )

        self.clinical_mlp = nn.Sequential(
            nn.Linear(d_cli, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # A lightweight gated fusion, similar in spirit to multimodal fusion heads.
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.Sigmoid(),
        )

        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, img_patches, cli_feat, cell_feat=None, group_slices=None, patch_mask=None):
        path_tokens = self.img_proj(img_patches)
        g_path, attn_path = self.path_pool(path_tokens, patch_mask)
        g_cli = self.clinical_mlp(cli_feat)

        fused_raw = torch.cat([g_path, g_cli], dim=1)
        fused = fused_raw * self.gate(fused_raw)
        risk = self.head(fused).squeeze(1)
        return risk, {
            "g_path": g_path,
            "g_cli": g_cli,
            "fused": fused,
            "attn_path": attn_path,
        }
'''

if "class MMAIInspiredCox" not in text:
    marker = "# =========================================================\n# 5. Training and evaluation\n# ========================================================="
    if marker not in text:
        raise RuntimeError("Cannot find insertion marker for Training and evaluation section.")
    text = text.replace(marker, class_code + "\n\n" + marker)
else:
    print("MMAIInspiredCox already exists. Skip class insertion.")

# -----------------------------------------------------------------------------
# 2. Add mmai_inspired to argparse choices
# -----------------------------------------------------------------------------
old_choices = 'choices=["mcat_adapted", "porpoise_style", "deepattnmisl"]'
new_choices = 'choices=["mcat_adapted", "porpoise_style", "deepattnmisl", "mmai_inspired"]'
if old_choices in text:
    text = text.replace(old_choices, new_choices)
elif '"mmai_inspired"' in text:
    print("mmai_inspired already appears in choices. Skip choices patch.")
else:
    raise RuntimeError("Cannot find model_name choices line to patch.")

# -----------------------------------------------------------------------------
# 3. Add build_model branch
# -----------------------------------------------------------------------------
old_branch = '''    if args.model_name == "deepattnmisl":
        return DeepAttnMISLCox(
            d_img=2048,
            d_model=args.d_model,
            dropout=args.dropout,
        )
'''
new_branch = '''    if args.model_name == "deepattnmisl":
        return DeepAttnMISLCox(
            d_img=2048,
            d_model=args.d_model,
            dropout=args.dropout,
        )
    if args.model_name == "mmai_inspired":
        return MMAIInspiredCox(
            d_img=2048,
            d_cli=d_cli,
            d_model=args.d_model,
            dropout=args.dropout,
        )
'''
if old_branch in text and "MMAIInspiredCox(" not in text[text.find("def build_model"): text.find("def build_model") + 2000]:
    text = text.replace(old_branch, new_branch)
elif "MMAIInspiredCox(" in text[text.find("def build_model"): text.find("def build_model") + 2500]:
    print("build_model already has MMAIInspiredCox. Skip build_model patch.")
else:
    raise RuntimeError("Cannot find deepattnmisl branch in build_model to patch.")

fp.write_text(text)
print(f"Patch applied to: {fp.resolve()}")
print(f"Backup saved to: {backup.resolve()}")
print("\nNow run:")
print("CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\")
print("torchrun --nproc_per_node=1 train_external_survival_baselines_5fold_ddp.py \\")
print("  --model_name mmai_inspired \\")
print("  --batch_size_per_gpu 4 \\")
print("  --use_amp")

