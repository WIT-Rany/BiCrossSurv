import torch
import torch.nn as nn
import torchvision.models as tvm


class PatchEncoder(nn.Module):
    """
    把 patch 图像编码成 patch embedding
    输入:  [B, N, 3, H, W]
    输出:  [B, N, D]
    """
    def __init__(self, out_dim=256, pretrained=False):
        super().__init__()

        if pretrained:
            weights = tvm.ResNet18_Weights.DEFAULT
        else:
            weights = None

        backbone = tvm.resnet18(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.proj = nn.Linear(feat_dim, out_dim)

    def forward(self, x):
        b, n, c, h, w = x.shape
        x = x.view(b * n, c, h, w)
        feat = self.backbone(x)          # [B*N, feat_dim]
        feat = self.proj(feat)           # [B*N, out_dim]
        feat = feat.view(b, n, -1)       # [B, N, out_dim]
        return feat


class AttnMIL(nn.Module):
    """
    patch-level attention pooling
    """
    def __init__(self, in_dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, mask=None):
        # x: [B, N, D]
        score = self.attn_net(x).squeeze(-1)   # [B, N]

        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))

        attn = torch.softmax(score, dim=1)     # [B, N]
        bag_feat = torch.sum(attn.unsqueeze(-1) * x, dim=1)  # [B, D]

        return bag_feat, attn


class CrossAttentionBlock(nn.Module):
    """
    单 token 查询 -> 病理 patch token
    """
    def __init__(self, d_model=256, n_heads=4, dropout=0.1):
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

        out, attn = self.attn(
            query=query,         # [B,1,D]
            key=key_value,       # [B,N,D]
            value=key_value,     # [B,N,D]
            key_padding_mask=key_padding_mask,
            need_weights=True
        )

        out = self.norm1(query + out)
        out = self.norm2(out + self.ffn(out))

        return out.squeeze(1), attn  # [B,D], [B,1,N]


class MultiModalEnd2EndSurv(nn.Module):
    """
    图像 + 细胞 + 临床 的端到端 Cox 生存模型
    """
    def __init__(
        self,
        d_cell,
        d_cli,
        d_model=256,
        n_heads=4,
        dropout=0.2,
        pretrained_backbone=False
    ):
        super().__init__()

        self.patch_encoder = PatchEncoder(
            out_dim=d_model,
            pretrained=pretrained_backbone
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

    def forward(self, patch_images, cell_feat, cli_feat, patch_mask=None):
        """
        patch_images: [B, N, 3, H, W]
        cell_feat:    [B, D_cell]
        cli_feat:     [B, D_cli]
        patch_mask:   [B, N]
        """
        img_tokens = self.patch_encoder(patch_images)   # [B,N,D]

        img_global, attn_mil = self.mil(img_tokens, patch_mask)

        cli_token = self.cli_proj(cli_feat).unsqueeze(1)     # [B,1,D]
        cli_guided, attn_cli = self.cli_to_img(cli_token, img_tokens, patch_mask)

        cell_token = self.cell_proj(cell_feat).unsqueeze(1)  # [B,1,D]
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
            "fused": fused,
        }
        return risk, aux


def cox_ph_loss(risk, time, event):
    """
    Cox 部分似然损失
    risk:  [B]
    time:  [B]
    event: [B]  1=发生事件, 0=删失
    """
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]

    log_cumsum_exp = torch.logcumsumexp(risk, dim=0)
    neg_log_lik = -(risk - log_cumsum_exp) * event
    return neg_log_lik.sum() / event.sum().clamp_min(1.0)