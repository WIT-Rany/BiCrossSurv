"""BiCrossSurv full-bag model. B: patients, N: patches, D: embedding width.

Masks use True for valid tokens; PyTorch key_padding_mask uses the inverse.
Forward returns scalar log-risk and intermediate attention/representation tensors.
See docs/model_walkthrough.md for the five-vector fusion and tensor contracts.
"""
import torch
import torch.nn as nn


class MaskedAttentionPool(nn.Module):
    """
    对 token 序列做注意力池化
    x:    [B, N, D]
    mask: [B, N]  True=有效
    """
    def __init__(self, d_model: int, hidden_dim: int = 128, dropout: float = 0.1):
        'Initialize MaskedAttentionPool layers and learned parameters.'
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, mask=None):
        # Mask before softmax so padding receives zero attention mass.
        'Pool valid tokens to [B,D] and return [B,N] weights.'
        s = self.score(x).squeeze(-1)  # [B, N]
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        a = torch.softmax(s, dim=1)
        pooled = torch.sum(a.unsqueeze(-1) * x, dim=1)
        return pooled, a


class BidirectionalCrossAttentionBlock(nn.Module):
    """
    真双向 cross-attention:
    A -> B
    B -> A

    x_a: [B, Na, D]
    x_b: [B, Nb, D]
    mask_a: [B, Na]
    mask_b: [B, Nb]
    """
    def __init__(self, d_model=256, n_heads=4, dropout=0.1):
        'Initialize BidirectionalCrossAttentionBlock layers and learned parameters.'
        super().__init__()

        self.a_to_b = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.b_to_a = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm_a1 = nn.LayerNorm(d_model)
        self.norm_a2 = nn.LayerNorm(d_model)
        self.norm_b1 = nn.LayerNorm(d_model)
        self.norm_b2 = nn.LayerNorm(d_model)

        self.ffn_a = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

    def forward(self, x_a, x_b, mask_a=None, mask_b=None):
        # A -> B：A 作为 query，B 作为 key/value
        'Update both token sequences with cross-attention, residuals and feed-forward layers.'
        key_padding_mask_b = None if mask_b is None else ~mask_b
        out_a, attn_a2b = self.a_to_b(
            query=x_a,
            key=x_b,
            value=x_b,
            key_padding_mask=key_padding_mask_b,
            need_weights=True
        )
        out_a = self.norm_a1(x_a + out_a)
        out_a = self.norm_a2(out_a + self.ffn_a(out_a))

        # B -> A：B 作为 query，A 作为 key/value
        key_padding_mask_a = None if mask_a is None else ~mask_a
        out_b, attn_b2a = self.b_to_a(
            query=x_b,
            key=x_a,
            value=x_a,
            key_padding_mask=key_padding_mask_a,
            need_weights=True
        )
        out_b = self.norm_b1(x_b + out_b)
        out_b = self.norm_b2(out_b + self.ffn_b(out_b))

        return out_a, out_b, attn_a2b, attn_b2a


class ClinicalTokenizer(nn.Module):
    """
    把 5 个临床变量做成 5 个 clinical tokens
    每个变量是一个 scalar -> d_model
    """
    def __init__(self, num_clinical_features: int, d_model: int = 256, dropout: float = 0.1):
        'Initialize ClinicalTokenizer layers and learned parameters.'
        super().__init__()
        self.num_clinical_features = num_clinical_features

        self.token_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            for _ in range(num_clinical_features)
        ])

        self.field_embed = nn.Parameter(torch.randn(1, num_clinical_features, d_model) * 0.02)

    def forward(self, x):
        """
        x: [B, C]
        """
        toks = []
        for i in range(self.num_clinical_features):
            xi = x[:, i:i+1]                      # [B, 1]
            ti = self.token_mlps[i](xi).unsqueeze(1)  # [B, 1, D]
            toks.append(ti)
        toks = torch.cat(toks, dim=1)            # [B, C, D]
        toks = toks + self.field_embed
        mask = torch.ones(toks.shape[:2], dtype=torch.bool, device=toks.device)
        return toks, mask


class CellTokenizer(nn.Module):
    """
    按预定义分组把 cell features -> 多个 cell tokens
    cell_group_dims: 每组维度列表，如 [10, 25, 80, ...]
    """
    def __init__(self, cell_group_dims, d_model: int = 256, dropout: float = 0.1):
        'Initialize CellTokenizer layers and learned parameters.'
        super().__init__()
        self.cell_group_dims = cell_group_dims

        self.group_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(gdim, d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            for gdim in cell_group_dims
        ])

        self.field_embed = nn.Parameter(torch.randn(1, len(cell_group_dims), d_model) * 0.02)

    def forward(self, x, group_slices):
        """
        x: [B, D_cell]
        group_slices: [(start, end), ...]
        """
        toks = []
        for i, (s, e) in enumerate(group_slices):
            xi = x[:, s:e]                       # [B, group_dim]
            ti = self.group_mlps[i](xi).unsqueeze(1)
            toks.append(ti)
        toks = torch.cat(toks, dim=1)           # [B, G, D]
        toks = toks + self.field_embed
        mask = torch.ones(toks.shape[:2], dtype=torch.bool, device=toks.device)
        return toks, mask


class MMAPDualPathV2FullBagSurvNet(nn.Module):
    """
    dualpath_v2:
    - full-bag pathology
    - multi-token clinical
    - multi-token cell
    - 真双向 cross-attention:
        clinical <-> pathology
        cell <-> pathology
    """
    def __init__(
        self,
        d_img: int,
        d_cli: int,
        d_cell: int,
        cell_group_dims,
        d_model: int = 256,
        n_heads: int = 4,
        dropout: float = 0.2
    ):
        'Initialize MMAPDualPathV2FullBagSurvNet layers and learned parameters.'
        super().__init__()

        self.d_cli = d_cli
        self.d_cell = d_cell
        self.cell_group_dims = cell_group_dims

        # pathology token projection
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # pathology global pooling
        self.path_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )

        # tokenizers
        self.clinical_tokenizer = ClinicalTokenizer(
            num_clinical_features=d_cli,
            d_model=d_model,
            dropout=dropout
        )

        self.cell_tokenizer = CellTokenizer(
            cell_group_dims=cell_group_dims,
            d_model=d_model,
            dropout=dropout
        )

        # bidirectional cross-attention
        self.cli_path_block = BidirectionalCrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        self.cell_path_block = BidirectionalCrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        # sequence pooling after bidirectional interaction
        self.cli_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )
        self.cell_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )
        self.path_pool_pc = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )
        self.path_pool_pm = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )

        # final head:
        # g_p
        # g_c2p
        # g_p2c
        # g_m2p
        # g_p2m
        self.head = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, img_patches, cli_feat, cell_feat, group_slices, patch_mask=None):
        """
        img_patches: [B, N, d_img]
        cli_feat:    [B, d_cli]
        cell_feat:   [B, d_cell]
        group_slices: list[(start,end), ...]
        patch_mask:  [B, N]
        """
        # pathology tokens
        path_tokens = self.img_proj(img_patches)          # [B, N, D]
        g_p, attn_path = self.path_pool(path_tokens, patch_mask)

        # clinical tokens
        cli_tokens, cli_mask = self.clinical_tokenizer(cli_feat)   # [B, C, D], [B, C]

        # cell tokens
        cell_tokens, cell_mask = self.cell_tokenizer(cell_feat, group_slices)  # [B, G, D], [B, G]

        # clinical <-> pathology
        cli_to_path_seq, path_to_cli_seq, attn_cli2path, attn_path2cli = self.cli_path_block(
            x_a=cli_tokens,
            x_b=path_tokens,
            mask_a=cli_mask,
            mask_b=patch_mask
        )
        # 这里 out_a 是 clinical->pathology 后的 clinical token 序列
        # out_b 是 pathology->clinical 后的 pathology token 序列
        g_c2p, attn_pool_cli = self.cli_pool(cli_to_path_seq, cli_mask)
        g_p2c, attn_pool_p2c = self.path_pool_pc(path_to_cli_seq, patch_mask)

        # cell <-> pathology
        cell_to_path_seq, path_to_cell_seq, attn_cell2path, attn_path2cell = self.cell_path_block(
            x_a=cell_tokens,
            x_b=path_tokens,
            mask_a=cell_mask,
            mask_b=patch_mask
        )
        g_m2p, attn_pool_cell = self.cell_pool(cell_to_path_seq, cell_mask)
        g_p2m, attn_pool_p2m = self.path_pool_pm(path_to_cell_seq, patch_mask)

        # Concatenation order is part of checkpoint compatibility; do not reorder.
        fused = torch.cat([g_p, g_c2p, g_p2c, g_m2p, g_p2m], dim=1)
        risk = self.head(fused).squeeze(1)

        aux = {
            "g_p": g_p,
            "g_c2p": g_c2p,
            "g_p2c": g_p2c,
            "g_m2p": g_m2p,
            "g_p2m": g_p2m,
            "attn_path": attn_path,
            "attn_cli2path": attn_cli2path,
            "attn_path2cli": attn_path2cli,
            "attn_cell2path": attn_cell2path,
            "attn_path2cell": attn_path2cell,
            "fused": fused,
        }
        return risk, aux


def cox_ph_loss(risk, time, event):
    """
    mini-batch Cox partial likelihood
    """
    # Historical cumulative-risk-set loss; retained for checkpoint provenance.
    # The portable example uses the explicit Breslow implementation in losses.py.
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]

    log_cumsum_exp = torch.logcumsumexp(risk, dim=0)
    neg_log_lik = -(risk - log_cumsum_exp) * event
    return neg_log_lik.sum() / event.sum().clamp_min(1.0)
