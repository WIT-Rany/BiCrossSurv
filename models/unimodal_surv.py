import torch
import torch.nn as nn


class TabularSurvMLP(nn.Module):
    """
    clinical-only / cell-only 共用的轻量 MLP + Cox
    """
    def __init__(self, in_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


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