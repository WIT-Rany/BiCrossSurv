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
        )

        out = self.norm1(query + out)
        out = self.norm2(out + self.ffn(out))
        return out.squeeze(1), attn_weights  # [B, D], [B, 1, N]


class MMAPAblationSurvNet(nn.Module):
    """
    可开关的主模型消融版

    支持：
    - use_cli_path: 是否保留 clinical 路径
    - use_cell_path: 是否保留 cell 路径
    - use_cross_attn: 是否使用 cross-attention
    - use_attnmil: 是否使用 AttnMIL（否则改为 mean pooling）
    """
    def __init__(
        self,
        d_img: int,
        d_cell: int,
        d_cli: int,
        d_model: int = 256,
        n_heads: int = 4,
        dropout: float = 0.2,
        use_cli_path: bool = True,
        use_cell_path: bool = True,
        use_cross_attn: bool = True,
        use_attnmil: bool = True
    ):
        super().__init__()

        self.use_cli_path = use_cli_path
        self.use_cell_path = use_cell_path
        self.use_cross_attn = use_cross_attn
        self.use_attnmil = use_attnmil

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

        if self.use_attnmil:
            self.mil = AttnMIL(
                in_dim=d_model,
                hidden_dim=d_model // 2,
                dropout=dropout
            )

        if self.use_cross_attn and self.use_cli_path:
            self.cli_to_img = CrossAttentionBlock(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout
            )

        if self.use_cross_attn and self.use_cell_path:
            self.cell_to_img = CrossAttentionBlock(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout
            )

        n_branches = 1 + int(self.use_cli_path) + int(self.use_cell_path)

        self.head = nn.Sequential(
            nn.Linear(d_model * n_branches, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def _masked_mean_pool(self, x, mask=None):
        if mask is None:
            return x.mean(dim=1)
        mask = mask.float().unsqueeze(-1)
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)

    def forward(self, img_patches, cell_feat, cli_feat, patch_mask=None):
        img_tokens = self.img_proj(img_patches)  # [B, N, d_model]

        if self.use_attnmil:
            img_global, attn_mil = self.mil(img_tokens, patch_mask)
        else:
            img_global = self._masked_mean_pool(img_tokens, patch_mask)
            attn_mil = None

        feats = [img_global]
        aux = {
            "attn_mil": attn_mil,
            "attn_cli": None,
            "attn_cell": None,
            "img_global": img_global,
            "cli_guided": None,
            "cell_guided": None,
            "cli_vec": None,
            "cell_vec": None,
        }

        if self.use_cli_path:
            cli_vec = self.cli_proj(cli_feat)  # [B, d_model]
            if self.use_cross_attn:
                cli_guided, attn_cli = self.cli_to_img(
                    cli_vec.unsqueeze(1), img_tokens, patch_mask
                )
                feats.append(cli_guided)
                aux["attn_cli"] = attn_cli
                aux["cli_guided"] = cli_guided
            else:
                feats.append(cli_vec)
                aux["cli_vec"] = cli_vec

        if self.use_cell_path:
            cell_vec = self.cell_proj(cell_feat)  # [B, d_model]
            if self.use_cross_attn:
                cell_guided, attn_cell = self.cell_to_img(
                    cell_vec.unsqueeze(1), img_tokens, patch_mask
                )
                feats.append(cell_guided)
                aux["attn_cell"] = attn_cell
                aux["cell_guided"] = cell_guided
            else:
                feats.append(cell_vec)
                aux["cell_vec"] = cell_vec

        fused = torch.cat(feats, dim=1)
        risk = self.head(fused).squeeze(1)
        aux["fused"] = fused
        return risk, aux


def cox_ph_loss(risk, time, event):
    """
    Cox 部分似然损失
    """
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]

    log_cumsum_exp = torch.logcumsumexp(risk, dim=0)
    neg_log_lik = -(risk - log_cumsum_exp) * event
    return neg_log_lik.sum() / event.sum().clamp_min(1.0)