import torch
import torch.nn as nn


class AttnMIL(nn.Module):
    """
    图像内部注意力聚合
    输入:
        x: [B, N, D]
        mask: [B, N]，True=有效
    输出:
        bag_feat: [B, D]
        attn: [B, N]
    """
    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, mask=None):
        score = self.attn_net(x).squeeze(-1)  # [B, N]

        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))

        attn = torch.softmax(score, dim=1)    # [B, N]
        bag_feat = torch.sum(attn.unsqueeze(-1) * x, dim=1)  # [B, D]
        return bag_feat, attn


class CrossAttentionBlock(nn.Module):
    """
    单 token 查询 -> 病理 patch token
    query: [B, 1, D]
    key/value: [B, N, D]
    """
    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, query, key_value, patch_mask=None):
        key_padding_mask = None
        if patch_mask is not None:
            key_padding_mask = ~patch_mask  # True 表示忽略

        out, attn_weights = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            need_weights=True
        )  # out: [B,1,D]

        out = self.norm1(query + out)
        out = self.norm2(out + self.ffn(out))
        return out.squeeze(1), attn_weights  # [B,D], [B,1,N]


class MMAPDualPathSurvNet(nn.Module):
    """
    正式主模型：
    patch-level SSL image features + cell features + clinical features
    -> Attention MIL
    -> clinical-to-image cross-attention
    -> cell-to-image cross-attention
    -> Cox risk head
    """
    def __init__(
        self,
        d_img: int,
        d_cell: int,
        d_cli: int,
        d_model: int = 256,
        n_heads: int = 4,
        dropout: float = 0.2
    ):
        super().__init__()

        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.cell_proj = nn.Sequential(
            nn.Linear(d_cell, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.cli_proj = nn.Sequential(
            nn.Linear(d_cli, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.mil = AttnMIL(
            in_dim=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )

        self.cli_to_img = CrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        self.cell_to_img = CrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, img_patches, cell_feat, cli_feat, patch_mask=None):
        """
        img_patches: [B, N, D_img]
        cell_feat:   [B, D_cell]
        cli_feat:    [B, D_cli]
        patch_mask:  [B, N]
        """
        img_tokens = self.img_proj(img_patches)          # [B,N,d_model]

        img_global, attn_mil = self.mil(img_tokens, patch_mask)

        cli_token = self.cli_proj(cli_feat).unsqueeze(1)     # [B,1,d_model]
        cli_guided, attn_cli = self.cli_to_img(cli_token, img_tokens, patch_mask)

        cell_token = self.cell_proj(cell_feat).unsqueeze(1)  # [B,1,d_model]
        cell_guided, attn_cell = self.cell_to_img(cell_token, img_tokens, patch_mask)

        fused = torch.cat([img_global, cli_guided, cell_guided], dim=1)
        risk = self.head(fused).squeeze(1)

        aux = {
            "attn_mil": attn_mil,     # [B,N]
            "attn_cli": attn_cli,     # [B,1,N]
            "attn_cell": attn_cell,   # [B,1,N]
            "img_global": img_global,
            "cli_guided": cli_guided,
            "cell_guided": cell_guided,
            "fused": fused
        }
        return risk, aux


def cox_ph_loss(risk, time, event):
    """
    Cox 部分似然损失
    risk:  [B]
    time:  [B]
    event: [B]  1=事件发生, 0=删失
    """
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]

    log_cumsum_exp = torch.logcumsumexp(risk, dim=0)
    neg_log_lik = -(risk - log_cumsum_exp) * event
    return neg_log_lik.sum() / event.sum().clamp_min(1.0)