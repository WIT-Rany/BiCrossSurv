import torch
import torch.nn as nn


class StackingCoxNet(nn.Module):
    """
    risk-level stacking baseline
    输入:
        x: [B, 3] -> [clinical_risk, cell_risk, image_risk]
    输出:
        risk: [B]
    """
    def __init__(self, in_dim=3):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(1)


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