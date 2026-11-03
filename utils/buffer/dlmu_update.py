"""Dual-logits memory update: class-balanced, positive dot-probability advantage.

Equivalent to SLER's advantage_only: rescore old memory and incoming images,
then retain the largest max(P_dot(y)-P_cos(y), 0) within each class quota.
"""
import torch


class DualLogitsMemoryUpdate:
    def __init__(self, params):
        self.params = params
        self.selection_generator = torch.Generator().manual_seed(getattr(params, 'seed', 2025))

    @staticmethod
    def scores(cos, dot, labels):
        return (dot.softmax(1)-cos.softmax(1)).gather(1, labels[:, None]).flatten().clamp_min(0)

    @torch.no_grad()
    def update(self, buffer, x, y, **kwargs):
        if not len(x):
            return []
        images = torch.cat((buffer.buffer_img[:buffer.current_index], x.detach()))
        labels = torch.cat((buffer.buffer_label[:buffer.current_index], y.detach()))
        modes = [(module, module.training) for module in buffer.model.modules()]
        scores = []
        try:
            buffer.model.eval()
            for start in range(0, len(images), self.params.test_batch):
                cos, dot, _ = buffer.model.cheat_forward(images[start:start+self.params.test_batch])
                scores.append(self.scores(cos, dot, labels[start:start+self.params.test_batch]))
        finally:
            for module, training in modes:
                module.training = training
        scores = torch.cat(scores)
        if not torch.isfinite(scores).all():
            raise ValueError('Non-finite DLMU scores; memory was not updated')
        classes, counts = labels.unique(sorted=True, return_counts=True)
        limit = getattr(self.params, 'mem_per_class', None)
        limits = [min(c, limit) if limit else c for c in counts.tolist()]
        quotas = [0]*len(limits)
        remaining = min(len(buffer.buffer_img), sum(limits))
        while remaining:
            for i, capacity in enumerate(limits):
                if remaining and quotas[i] < capacity:
                    quotas[i] += 1
                    remaining -= 1
        chosen = []
        for cls, quota in zip(classes, quotas):
            indices = (labels == cls).nonzero(as_tuple=True)[0]
            permutation = torch.randperm(len(indices), generator=self.selection_generator).to(indices.device)
            ranked = torch.argsort(scores[indices[permutation]], descending=True, stable=True)
            chosen.append(indices[permutation[ranked[:quota]]])
        selected = torch.cat(chosen)
        size = len(selected)
        buffer.buffer_img[:size].copy_(images[selected])
        buffer.buffer_label[:size].copy_(labels[selected])
        buffer.current_index = size
        buffer.n_seen_so_far += len(x)
        if self.params.buffer_tracker:
            tracker = buffer.buffer_tracker
            tracker.class_index_cache.clear()
            tracker.class_num_cache.fill(0)
            for index, cls in enumerate(labels[selected].tolist()):
                tracker.class_index_cache[cls].add(index)
                tracker.class_num_cache[cls] += 1
        return list(range(size))
