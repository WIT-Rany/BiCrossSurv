"""Stable Breslow Cox objective for the portable example.

Historical scripts retain their original cumulative-sum implementation.
"""
import torch


def cox_partial_likelihood(risk, time, event):
    """Negative mean event log partial likelihood for vectors [B].

    Larger risk means shorter survival; event=1 means observed event. All
    patients with time >= an event time form its risk set (Breslow ties).
    Supply the whole training cohort for a complete training risk set.
    """
    risk, time, event = (x.reshape(-1) for x in (risk, time, event))
    if not (risk.shape == time.shape == event.shape):
        raise ValueError('risk, time and event must have the same length')
    if not all(torch.isfinite(x).all() for x in (risk, time, event)):
        raise ValueError('Cox inputs must be finite')
    if not ((event == 0) | (event == 1)).all() or not (time > 0).all():
        raise ValueError('event must be 0/1 and time must be positive')
    if event.sum() == 0:
        raise ValueError('At least one observed event is required')
    # Each row is an event candidate; each column is a potentially at-risk patient.
    at_risk = time[None, :] >= time[:, None]
    scores = risk[None, :].expand(len(risk), -1).masked_fill(~at_risk, -torch.inf)
    denominator = torch.logsumexp(scores, dim=1)  # Stable log of summed hazards.
    return (event * (denominator - risk)).sum() / event.sum()
