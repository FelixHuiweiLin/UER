import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from utils.setup_elements import setup_architecture, default_trick
from agents.dler import DualLogitsExperienceReplay
from agents.uer import UnbiasExperienceReplay
from utils.buffer.dlmu_update import DualLogitsMemoryUpdate


class DLERTest(unittest.TestCase):
    def test_probability_advantage(self):
        cos = torch.tensor([[2., 0.], [0., 2.]])
        dot = torch.tensor([[0., 2.], [2., 0.]])
        score = DualLogitsMemoryUpdate.scores(cos, dot, torch.tensor([0, 0]))
        torch.testing.assert_close(score, torch.tensor([0., torch.tanh(torch.tensor(1.)).item()]))

    def test_train_replay_update_evaluate_cpu(self):
        torch.set_num_threads(1)
        for agent, update, scale, dataset, size in [
            ('DLER', 'DLMU', 0.5, 'cifar10', 32),
            ('DLER', 'random', 0., 'cifar10', 32),
            ('UER', 'random', 0., 'cifar10', 32),
            ('DLER', 'DLMU', 0.5, 'tiny_imagenet', 64),
            ('UER', 'random', 0., 'tinyimagenet', 64)]:
            with self.subTest(update=update):
                torch.manual_seed(4)
                params = SimpleNamespace(agent=agent, data=dataset, cuda=False,
                    epoch=1, batch=4, verbose=False, update=update, retrieve='random',
                    mem_size=6, eps_mem_batch=4, mem_iters=1, test_batch=4,
                    buffer_tracker=True, seed=4, uer_alpha=1., uer_beta=0.5,
                    uer_scale=scale, trick=dict(default_trick), error_analysis=False)
                model = setup_architecture(params)
                agent_class = UnbiasExperienceReplay if agent == 'UER' else DualLogitsExperienceReplay
                learner = agent_class(model, torch.optim.SGD(model.parameters(), lr=.01), params)
                before = model.linear.L.weight.detach().clone()
                for labels in ([0, 1]*4, [2, 3]*4):
                    x = np.random.default_rng(4).integers(0, 256, (8, size, size, 3), dtype=np.uint8)
                    learner.train_learner(x, np.array(labels))
                self.assertFalse(torch.equal(before, model.linear.L.weight))
                self.assertEqual(learner.buffer.current_index, 6)
                self.assertEqual(learner.buffer.n_seen_so_far, 16)
                if update == 'DLMU':
                    _, counts = learner.buffer.buffer_label.unique(return_counts=True)
                    self.assertEqual(len(counts), 4)
                    self.assertLessEqual(int(counts.max()-counts.min()), 1)
                logits = model(torch.rand(2, 3, size, size))
                self.assertTrue(torch.isfinite(logits).all())
                acc = learner.evaluate([DataLoader(TensorDataset(torch.rand(4,3,size,size), torch.tensor([0,1,2,3])), batch_size=4)])
                self.assertTrue(np.isfinite(acc).all())

    def test_uer_defaults_and_conflicts(self):
        torch.set_num_threads(1)
        params = SimpleNamespace(agent='UER', data='cifar10', cuda=False,
            epoch=1, batch=4, verbose=False, retrieve='random', mem_size=6,
            eps_mem_batch=4, mem_iters=1, buffer_tracker=False)
        model = setup_architecture(params)
        learner = UnbiasExperienceReplay(model, torch.optim.SGD(model.parameters(), lr=.01), params)
        self.assertEqual(params.update, 'random')
        self.assertEqual(learner.uer_scale, 0.)
        params.update = 'DLMU'
        with self.assertRaisesRegex(ValueError, 'update=random'):
            UnbiasExperienceReplay(model, learner.opt, params)
        params.update = 'random'
        params.uer_scale = .5
        with self.assertRaisesRegex(ValueError, 'uer_scale=0'):
            UnbiasExperienceReplay(model, learner.opt, params)

    def test_dataset_model_dimensions(self):
        torch.set_num_threads(1)
        for name, size in [('cifar10',32), ('cifar100',32), ('mini_imagenet',84), ('core50',128), ('openloris',50)]:
            model = setup_architecture(SimpleNamespace(agent='DLER', data=name)).eval()
            with torch.no_grad():
                cos, dot, features = model.cheat_forward(torch.rand(2,3,size,size))
            self.assertEqual(cos.shape, dot.shape)
            self.assertEqual(features.shape[1], model.linear.L.in_features)


if __name__ == '__main__':
    unittest.main()
