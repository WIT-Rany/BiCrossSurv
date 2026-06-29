import torch
import torch.nn as nn


class MeanPoolSurvNet(nn.Module):
    """
    image-only mean pooling baseline
    输入:
        img_patches: [B, N, D_img]
        patch_mask:  [B, N]  True=有效
    输出:
        risk: [B]
    """
    def __init__(self, d_img=2048, d_model=256, dropout=0.2):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, img_patches, patch_mask=None):
        x = self.img_proj(img_patches)  # [B, N, d_model]

        if patch_mask is None:
            pooled = x.mean(dim=1)
        else:
            mask = patch_mask.float().unsqueeze(-1)   # [B, N, 1]
            x = x * mask
            pooled = x.sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)

        risk = self.head(pooled).squeeze(1)
        return risk


class AttnMIL(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.1):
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

        attn = torch.softmax(score, dim=1)
        pooled = torch.sum(attn.unsqueeze(-1) * x, dim=1)
        return pooled, attn


class AttnMILSurvNet(nn.Module):
    """
    image-only attention MIL baseline
    """
    def __init__(self, d_img=2048, d_model=256, dropout=0.2):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.mil = AttnMIL(
            in_dim=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, img_patches, patch_mask=None):
        x = self.img_proj(img_patches)        # [B, N, d_model]
        pooled, attn = self.mil(x, patch_mask)
        risk = self.head(pooled).squeeze(1)
        return risk, attn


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