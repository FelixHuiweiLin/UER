"""Unbias Experience Replay (UER)."""
from agents.dler import DualLogitsExperienceReplay


class UnbiasExperienceReplay(DualLogitsExperienceReplay):
    """Dual-logits replay with reservoir memory and no contrastive loss."""

    def __init__(self, model, opt, params):
        if getattr(params, 'update', None) not in (None, 'random'):
            raise ValueError('UER requires update=random')
        if getattr(params, 'uer_scale', None) not in (None, 0):
            raise ValueError('UER requires uer_scale=0')
        params.update = 'random'
        params.uer_scale = 0.0
        super().__init__(model, opt, params)
