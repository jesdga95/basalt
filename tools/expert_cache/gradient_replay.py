#!/usr/bin/env python3
"""Bounded gradient replay for a residual cache-policy adapter, with measured optimizer state."""
import sys
sys.dont_write_bytecode = True
import copy
import hashlib
import time

import numpy as np
import torch
from torch.nn import functional as F

from fast_temporal import delayed_with_features
from online_features import HORIZONS


class AdapterView:
    def __init__(self, base, base_reuse):
        self.base = base
        probabilities = np.clip(np.asarray(base_reuse, dtype=np.float32), 1e-5, 1 - 1e-5)
        self.base_logits = np.log(probabilities / (1 - probabilities)).astype(np.float32)
        if self.base_logits.shape[-2] != len(base.horizons):
            raise ValueError('adapter baseline and horizon geometry differ')

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def ram(self):
        return self.base.ram

    @ram.setter
    def ram(self, value):
        self.base.ram = value

    def features(self, token, layer, experts, home=2):
        experts = np.asarray(experts, dtype=np.int64)
        raw = self.base.features(token, layer, experts, home)
        baseline = self.base_logits[token, layer][:, experts].T
        return np.concatenate((raw, baseline), axis=1)

    def delayed_updates(self, stride=4, max_pending=524288):
        return delayed_with_features(self, stride, max_pending)

    def candidate_provider(self, model, base_reuse=None):
        def provide(token, layer, candidates):
            return model.predict(self.features(token, layer, candidates, home=2))
        return provide


class ResidualAdapter(torch.nn.Module):
    def __init__(self, horizons=HORIZONS, hidden=64, seed=47, residual_scale=4):
        super().__init__()
        self.horizons = tuple(horizons)
        self.residual_scale = residual_scale
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.input = torch.nn.Linear(128, hidden)
            self.output = torch.nn.Linear(hidden, len(self.horizons))
        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, x):
        return self.residual_scale * torch.tanh(self.output(torch.relu(self.input(x))))

    def predict(self, x, base=None):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        with torch.no_grad():
            values = torch.from_numpy(x)
            baseline = values[:, 128:]
            residual = self(values[:, :128])
            probability = torch.sigmoid(baseline + residual).numpy().T
        return np.clip(probability, 1e-5, 1 - 1e-5)


class ReplayBuffer:
    def __init__(self, dimensions, capacity=8192, seed=53):
        self.capacity = capacity
        self.features = np.zeros((capacity, dimensions), dtype=np.float16)
        self.horizon = np.zeros(capacity, dtype=np.uint8)
        self.target = np.zeros(capacity, dtype=np.uint8)
        self.soft_logit = np.zeros(capacity, dtype=np.float16)
        self.count = self.seen = 0
        self.rng = np.random.default_rng(seed)

    def add(self, x, horizon, target, soft_logit):
        stored = []
        self.last_source_indices = []
        for source_index, (row, h, label, soft) in enumerate(zip(x, horizon, target, soft_logit)):
            self.seen += 1
            if self.count < self.capacity:
                index = self.count
                self.count += 1
            else:
                index = int(self.rng.integers(self.seen))
                if index >= self.capacity:
                    continue
            self.features[index] = row.astype(np.float16)
            self.horizon[index] = h
            self.target[index] = label
            self.soft_logit[index] = soft
            stored.append(index)
            self.last_source_indices.append(source_index)
        return stored

    def rows(self, indices):
        return (self.features[indices].astype(np.float32), self.horizon[indices].astype(np.int64),
                self.target[indices].astype(np.float32), self.soft_logit[indices].astype(np.float32))

    def sample(self, count):
        indices = self.rng.choice(self.count, size=min(count, self.count), replace=False)
        return self.rows(indices)

    def stats(self):
        stride = self.features.shape[1] * 2 + 4
        return {'allocated_bytes': self.features.nbytes + self.horizon.nbytes + self.target.nbytes +
                                  self.soft_logit.nbytes,
                'occupied_bytes': self.count * stride, 'capacity': self.capacity,
                'count': self.count, 'seen': self.seen, 'sample': 'uniform reservoir'}


class GradientLearner:
    def __init__(self, mode, horizons=HORIZONS, hidden=64, learning_rate=1e-3, replay_capacity=8192,
                 new_batch=72, replay_batch=8, warmup_steps=100, fisher_decay=.99,
                 ewc_strength=.01, seed=47, optimizer='adamw'):
        if mode not in ('new_only', 'er', 'der', 'der_ewc'):
            raise ValueError('unknown gradient replay mode')
        self.mode = mode
        self.horizons = tuple(horizons)
        self.model = ResidualAdapter(horizons, hidden=hidden, seed=seed)
        self.learning_rate = learning_rate
        self.optimizer_name = optimizer
        self.new_batch, self.replay_batch = new_batch, replay_batch
        self.warmup_steps = warmup_steps
        self.fisher_decay, self.ewc_strength = fisher_decay, ewc_strength
        if optimizer == 'adamw':
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0)
        elif optimizer == 'rmsprop':
            self.optimizer = torch.optim.RMSprop(self.model.parameters(), lr=learning_rate, alpha=.99,
                                                 momentum=0, weight_decay=0)
        elif optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate, momentum=.9,
                                             weight_decay=0)
        else:
            raise ValueError('unknown optimizer')
        self.slow_state = copy.deepcopy(self.model.state_dict())
        self.fisher = {name: torch.zeros_like(parameter) for name, parameter in self.model.named_parameters()}
        self.replay = ReplayBuffer(128 + len(horizons), replay_capacity, seed=seed + 1) if mode != 'new_only' else None
        self.rng = np.random.default_rng(seed + 2)
        self.pending = []
        self.update_steps = self.warmup_counter = self.update_ns = 0
        self.accepted = self.rollbacks = 0

    def full_logits(self, x, horizon=None):
        values = torch.from_numpy(np.asarray(x, dtype=np.float32))
        logits = values[:, 128:] + self.model(values[:, :128])
        if horizon is not None:
            indices = torch.from_numpy(np.asarray(horizon, dtype=np.int64))
            logits = logits[torch.arange(len(values)), indices]
        return logits

    def loss(self, x, horizon, target):
        with torch.no_grad():
            values = F.binary_cross_entropy_with_logits(self.full_logits(x, horizon),
                torch.from_numpy(np.asarray(target, dtype=np.float32)), reduction='none')
        return values.numpy()

    def observe(self, x, horizon, target):
        self.pending.append((np.asarray(x, dtype=np.float32), int(horizon), int(target)))
        if len(self.pending) >= self.new_batch:
            self.step()

    def sample_replay(self):
        return self.replay.sample(self.replay_batch)

    def store_replay(self, x, horizon, target, soft):
        self.replay.add(x, horizon, target, soft)
        self.replay.last_source_indices = []

    def step(self):
        if not self.pending:
            return
        started = time.perf_counter_ns()
        x = np.stack([row[0] for row in self.pending])
        horizon = np.asarray([row[1] for row in self.pending], dtype=np.int64)
        target = np.asarray([row[2] for row in self.pending], dtype=np.float32)
        new_logits = self.full_logits(x, horizon)
        soft = new_logits.detach().numpy()
        new_loss = F.binary_cross_entropy_with_logits(new_logits, torch.from_numpy(target), reduction='none')
        losses = [new_loss.sum()]
        total = len(x)
        if self.replay is not None and self.replay.count:
            rx, rh, rt, rs = self.sample_replay()
            replay_logits = self.full_logits(rx, rh)
            hard = F.binary_cross_entropy_with_logits(replay_logits, torch.from_numpy(rt), reduction='none')
            if self.mode in ('der', 'der_ewc'):
                distill = F.binary_cross_entropy_with_logits(replay_logits, torch.from_numpy(rs), reduction='none')
                replay_loss = .5 * hard + .5 * distill
            else:
                replay_loss = hard
            losses.append(replay_loss.sum())
            total += len(rx)
        loss = sum(losses) / total
        if self.mode == 'der_ewc':
            penalty = sum(torch.sum(self.fisher[name] * (parameter - self.slow_state[name]) ** 2)
                          for name, parameter in self.model.named_parameters())
            loss = loss + self.ewc_strength * penalty / sum(p.numel() for p in self.model.parameters())
        factor = min(1, (self.warmup_counter + 1) / self.warmup_steps)
        for group in self.optimizer.param_groups:
            group['lr'] = self.learning_rate * factor
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = {name: parameter.grad.detach().clone() for name, parameter in self.model.named_parameters()}
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
        self.optimizer.step()
        with torch.no_grad():
            for name, gradient in gradients.items():
                self.fisher[name].mul_(self.fisher_decay).add_((1 - self.fisher_decay) * gradient * gradient)
        if self.replay is not None:
            self.store_replay(x, horizon, target, soft)
        self.pending = []
        self.update_steps += 1
        self.warmup_counter += 1
        self.update_ns += time.perf_counter_ns() - started

    def flush(self):
        self.step()

    def reset_optimizer(self):
        self.optimizer.state.clear()
        self.warmup_counter = 0

    def promote(self):
        self.slow_state = copy.deepcopy(self.model.state_dict())
        self.accepted += 1

    def rollback(self):
        self.model.load_state_dict(self.slow_state)
        self.optimizer.state.clear()
        self.warmup_counter = 0
        self.rollbacks += 1

    def state_stats(self):
        parameters = sum(parameter.numel() for parameter in self.model.parameters())
        parameter_bytes = sum(parameter.detach().numpy().nbytes for parameter in self.model.parameters())
        optimizer_bytes = sum(value.numel() * value.element_size() for state in self.optimizer.state.values()
                              for value in state.values() if isinstance(value, torch.Tensor))
        fisher_bytes = sum(value.numpy().nbytes for value in self.fisher.values())
        slow_bytes = sum(value.numpy().nbytes for value in self.slow_state.values())
        return {'mode': self.mode, 'optimizer': self.optimizer_name,
                'parameters': parameters, 'parameter_bytes': parameter_bytes,
                'optimizer_bytes': optimizer_bytes, 'fisher_bytes': fisher_bytes,
                'slow_anchor_bytes': slow_bytes, 'replay': self.replay.stats() if self.replay else None,
                'update_steps': self.update_steps, 'update_ns': self.update_ns,
                'accepted': self.accepted, 'rollbacks': self.rollbacks,
                'learning_rate': self.learning_rate, 'replay_ratio': self.replay_batch /
                (self.new_batch + self.replay_batch), 'training_checkpoint': False}


def export_residual_adapter(learner, base_context, path, metadata=None):
    if type(learner.model) is not ResidualAdapter or learner.model.input.in_features != 128:
        raise ValueError('only the full-feature residual adapter can be exported')
    if len(learner.horizons) != 4:
        raise ValueError('runtime residual export needs four horizons')
    with open(base_context, 'rb') as source:
        base_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    payload = {'format': 1, 'type': 'context_residual_cache_adapter',
               'horizons': list(learner.horizons), 'hidden': learner.model.input.out_features,
               'residual_scale': learner.model.residual_scale,
               'base_context_path': str(base_context), 'base_context_sha256': base_hash,
               'state_dict': {name: value.detach().cpu().clone() for name, value in learner.model.state_dict().items()},
               'metadata': dict(metadata or {})}
    torch.save(payload, path)
    with open(path, 'rb') as exported:
        return hashlib.file_digest(exported, 'sha256').hexdigest()
