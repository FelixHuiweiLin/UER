"""Dual-logits Experience Replay (DLER), adapted from SLER."""
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from agents.base import ContinualLearner
from continuum.data_utils import dataset_transform
from utils.setup_elements import transforms_match, input_size_match
from utils.loss import SupConLoss


class DualLogitsExperienceReplay(ContinualLearner):
    def __init__(self, model, opt, params):
        if getattr(params, 'update', None) is None:
            params.update = 'DLMU'
        super().__init__(model, opt, params)
        from utils.buffer.buffer import Buffer
        self.buffer = Buffer(model, params)
        self.uer_alpha = getattr(params, 'uer_alpha', 1.0)
        self.uer_beta = getattr(params, 'uer_beta', 0.3)
        self.uer_scale = getattr(params, 'uer_scale', 0.5)
        self.augment = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(tuple(input_size_match[self.data][1:]), scale=(0.2, 1.)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2), transforms.ToTensor()])
        self.supcon = SupConLoss(temperature=0.09, contrast_mode='all')

    def _views(self, x):
        augmented = torch.stack([self.augment(image.cpu()) for image in x]).to(x.device)
        return torch.cat((x, augmented))

    def train_learner(self, x_train, y_train):
        self.before_train(x_train, y_train)
        loader = DataLoader(dataset_transform(x_train, y_train, transform=transforms_match[self.data]),
                            batch_size=self.batch, shuffle=True, drop_last=True)
        self.model.train()
        device = next(self.model.parameters()).device
        for _ in range(self.epoch):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                views = self._views(x)
                labels = y.repeat(2)
                for _ in range(self.params.mem_iters):
                    cos, dot, features = self.model.cheat_forward(views)
                    loss = self.uer_alpha * self.criterion(cos, labels) + (1-self.uer_alpha) * self.criterion(dot, labels)
                    self.opt.zero_grad()
                    mx, my = self.buffer.retrieve(x=x, y=y)
                    if len(mx):
                        mc, md, mf = self.model.cheat_forward(self._views(mx))
                        loss = loss + (1-self.uer_beta)*self.criterion(mc, my.repeat(2)) + self.uer_beta*self.criterion(md, my.repeat(2))
                        if self.uer_scale:
                            original = torch.cat((mf[:len(mx)], features[:len(x)]))
                            augmented = torch.cat((mf[len(mx):], features[len(x):]))
                            paired = torch.stack((F.normalize(original, dim=1), F.normalize(augmented, dim=1)), dim=1)
                            loss = loss + self.uer_scale*self.supcon(paired, torch.cat((my, y)))
                    loss.backward()
                    self.opt.step()
                self.buffer.update(x, y)
        self.after_train()
