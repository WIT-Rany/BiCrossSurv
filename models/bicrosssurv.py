"""Public entry point to the actual research model, preserving checkpoint keys.

See docs/model_walkthrough.md for tensor dimensions and attention directions.
"""
from .mmap_dualpath_v2_fullbag_surv import MMAPDualPathV2FullBagSurvNet

# This is the actual architecture, not a simplified demonstration network.
BiCrossSurv = MMAPDualPathV2FullBagSurvNet
