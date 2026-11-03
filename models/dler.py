"""Shared cosine/dot classifier used by Dual-logits Experience Replay."""
import torch
from torch import nn
from .resnet import ResNet, BasicBlock

class distLinear(nn.Module):
    def __init__(self, indim, outdim, weight=None):
        super(distLinear, self).__init__()
        self.L = nn.Linear(indim, outdim, bias = True)
        if weight is not None:
            self.L.weight.data = Variable(weight)
        self.scale_factor = 10
        # self.scale_factor = Parameter(torch.Tensor(1))
        # self.weight = self.L.weight

    def logits(self, x):
        '''Apply the last FC linear mapping to get logits'''
        x = self.L(x)
        return x

    # def half_forward(self, x):
    #     num = 80
    #     half_x = x[:, 0:num]
    #     # x_norm = torch.norm(half_x, p=2, dim =1).unsqueeze(1).expand_as(half_x)
    #     # x_normalized = half_x.div(x_norm+ 0.000001)
    #
    #     half_weight = self.L.weight[:, 0:num]
    #
    #     # L_norm = torch.norm(half_weight, p=2, dim =1).unsqueeze(1).expand_as(half_weight.data)
    #     # weight_normalized = half_weight.div(L_norm + 0.000001)
    #     scores = torch.mm(half_x,half_weight.transpose(0,1))
    #     return scores

    def forward(self, x):
        x_norm = torch.norm(x, p=2, dim =1).unsqueeze(1).expand_as(x)
        x_normalized = x.div(x_norm+ 0.000001)

        L_norm = torch.norm(self.L.weight, p=2, dim =1).unsqueeze(1).expand_as(self.L.weight.data)
        weight_normalized = self.L.weight.div(L_norm + 0.000001)
        cos_dist = torch.mm(x_normalized,weight_normalized.transpose(0,1))
        scores = self.scale_factor * cos_dist
        # scores = torch.mm(x, self.L.weight.transpose(0, 1))
        return scores


class DualLogitsResNet(ResNet):
    def __init__(self, nclasses, feature_dim):
        super().__init__(BasicBlock, [2, 2, 2, 2], nclasses, 20, True)
        self.linear = distLinear(feature_dim, nclasses)

    def cheat_forward(self, x):
        features = self.features(x)
        return self.linear(features), self.linear.logits(features), features

    def forward(self, x):
        return self.cheat_forward(x)[1]
