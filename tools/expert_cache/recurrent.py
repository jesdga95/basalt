#!/usr/bin/env python3
"""Train a tiny routing-only GRU for next-layer prediction and multi-horizon expert reuse.

PyTorch is an optional, CPU-only training dependency. Basalt does not link or import it.
Whole tasks are split by capture.py; this trainer never evaluates the test split.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import math
import random
import struct
import time
from pathlib import Path

import numpy as np
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    raise SystemExit('recurrent training needs CPU PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu') from exc

import sequence_data
import trace_model
import router_scores
import train as eviction

HORIZONS = (1, 4, 16, 64)
BINARY_HEADER = struct.Struct('<8sIIIIIIIQ')
TENSOR_HEADER = struct.Struct('<IIQ')


def export_binary(model, path, extra_state=None, version=None):
    payload = bytearray()
    state = dict(model.state_dict())
    if extra_state:
        state.update(extra_state)
    for name, tensor in sorted(state.items()):
        value = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype='<f4')
        if not np.isfinite(value).all() or value.ndim > 4 or len(name) > 127:
            raise ValueError(f'invalid recurrent tensor {name}')
        encoded = name.encode()
        payload += TENSOR_HEADER.pack(len(encoded), value.ndim, value.nbytes)
        payload += struct.pack(f'<{value.ndim}I', *value.shape)
        payload += encoded
        payload += value.tobytes()
    total = BINARY_HEADER.size + len(payload)
    if version is None:
        version = 5 if model.uses_context else {'biased': 2, 'raw_bias': 3, 'raw_bias_fixed': 4}[model.feature_mode] if model.uses_scores else 1
    header = BINARY_HEADER.pack(b'BSTGRU01', version, model.layers, model.experts, model.width, model.hidden,
                                len(HORIZONS), len(state), total)
    Path(path).write_bytes(header + payload)


def export_residual_binary(model, adapter_path, path):
    if not model.uses_context or model.context_dimensions != 16 or model.prompt_dimensions != 56:
        raise ValueError('residual export needs the 16D/56D context model')
    adapter_path = Path(adapter_path)
    adapter = torch.load(adapter_path, map_location='cpu', weights_only=True)
    base_path = Path(adapter['base_context_path'])
    if adapter.get('format') != 1 or adapter.get('type') != 'context_residual_cache_adapter' or \
            adapter.get('horizons') != list(HORIZONS) or adapter.get('hidden') != 64 or \
            adapter.get('residual_scale') != 4 or not base_path.is_file():
        raise ValueError('incompatible residual adapter')
    base_hash = hashlib.sha256(base_path.read_bytes()).hexdigest()
    if adapter['base_context_sha256'] != base_hash:
        raise ValueError('residual adapter and frozen context checkpoint differ')
    checkpoint = torch.load(base_path, map_location='cpu', weights_only=True)
    state = model.state_dict()
    if set(checkpoint['state_dict']) != set(state) or \
            any(not torch.equal(checkpoint['state_dict'][name], value) for name, value in state.items()):
        raise ValueError('loaded context model does not match its checkpoint')
    extra = {'residual.' + name: value for name, value in adapter['state_dict'].items()}
    extra['residual.scale'] = torch.tensor([4.0])
    export_binary(model, path, extra, version=6)
    report = {'format': 6, 'model': str(path), 'model_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              'base_context': str(base_path), 'base_context_sha256': base_hash,
              'adapter': str(adapter_path), 'adapter_sha256': hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
              'layers': model.layers, 'experts': model.experts, 'width': model.width, 'hidden': model.hidden,
              'residual_hidden': 64, 'residual_parameters': sum(value.numel() for value in adapter['state_dict'].values()),
              'adapter_metadata': adapter.get('metadata', {})}
    Path(str(path) + '.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


class TinyRecurrentPolicy(nn.Module):
    def __init__(self, layers, experts, width=16, hidden=32):
        super().__init__()
        self.layers, self.experts, self.width, self.hidden = layers, experts, width, hidden
        self.uses_scores = False
        self.uses_context = False
        self.expert_embedding = nn.Embedding(experts, width)
        nn.init.normal_(self.expert_embedding.weight, std=.05)
        self.layer_embedding = nn.Embedding(layers, width)
        self.mode_embedding = nn.Embedding(2, width)
        self.horizon_embedding = nn.Embedding(len(HORIZONS), width)
        self.gru = nn.GRUCell(2 * width, hidden)
        self.next_query = nn.Linear(hidden + 3 * width, width)
        self.reuse_query = nn.Linear(hidden + 3 * width, width)
        self.reuse_history = nn.Linear(6, len(HORIZONS), bias=False)
        self.next_bias = nn.Parameter(torch.zeros(2, layers, experts))
        self.reuse_bias = nn.Parameter(torch.zeros(len(HORIZONS), layers, experts))
        self.initial_hidden = nn.Parameter(torch.zeros(layers, hidden))

    def query(self, linear, hidden, layer_ids, mode, pooled=None):
        layer = self.layer_embedding(layer_ids).expand(hidden.shape[0], -1, -1)
        mode = self.mode_embedding.weight[mode].view(1, 1, -1).expand_as(layer)
        parts = (hidden, pooled, layer, mode) if pooled is not None else (hidden, layer, mode)
        return linear(torch.cat(parts, dim=-1))

    def forward(self, expert_ids, include_reuse=False, resets=None, router_logits=None, router_bias=None,
                router_context=None, prompt_features=None):
        batch, tokens, layers, _ = expert_ids.shape
        if layers != self.layers:
            raise ValueError('layer geometry mismatch')
        if self.uses_scores:
            if router_logits is None or router_bias is None or router_logits.shape != (batch, tokens, layers, self.experts) \
                    or router_bias.shape != router_logits.shape:
                raise ValueError('router score geometry mismatch')
        elif router_logits is not None or router_bias is not None:
            raise ValueError('selected-ID model cannot consume router scores')
        if self.uses_context:
            if router_context is None or prompt_features is None or \
                    router_context.shape != (batch, tokens, layers, self.context_dimensions) or \
                    prompt_features.shape != (batch, tokens, self.prompt_dimensions):
                raise ValueError('context feature geometry mismatch')
        elif router_context is not None or prompt_features is not None:
            raise ValueError('selected-ID or score model cannot consume context features')
        hidden = self.initial_hidden.unsqueeze(0).expand(batch, -1, -1).clone()
        layer_ids = torch.arange(layers, device=expert_ids.device)
        last = torch.full((batch, layers, self.experts), -1, dtype=expert_ids.dtype, device=expert_ids.device)
        gap = torch.zeros_like(last)
        count = torch.zeros((batch, layers, self.experts), dtype=torch.float32, device=expert_ids.device)
        heat32 = torch.zeros_like(count)
        heat256 = torch.zeros_like(count)
        next_layers, next_tokens, reuse = [], [], []
        for t in range(tokens):
            if resets is not None and resets[:, t].any():
                reset = resets[:, t].view(batch, 1, 1)
                hidden = torch.where(reset, self.initial_hidden.unsqueeze(0), hidden)
                if include_reuse:
                    last = torch.where(reset, torch.full_like(last, -1), last)
                    gap = torch.where(reset, torch.zeros_like(gap), gap)
                    count = torch.where(reset, torch.zeros_like(count), count)
                    heat32 = torch.where(reset, torch.zeros_like(heat32), heat32)
                    heat256 = torch.where(reset, torch.zeros_like(heat256), heat256)
            ids = expert_ids[:, t]
            valid = ids >= 0
            embedded = self.expert_embedding(ids.clamp_min(0)) * valid.unsqueeze(-1)
            pooled = embedded.sum(dim=2) / valid.sum(dim=2, keepdim=True).clamp_min(1)
            layer = self.layer_embedding(layer_ids).unsqueeze(0).expand(batch, -1, -1)
            router_features = None
            inputs = (pooled, layer)
            query_pool = pooled
            if self.uses_context:
                projected = (router_context[:, t] - self.context_mean) / self.context_std
                prompt = (prompt_features[:, t] - self.prompt_mean) / self.prompt_std
                prompt_encoded = self.prompt_input(prompt).unsqueeze(1).expand(-1, layers, -1)
                encoded = torch.cat((self.context_input(projected), prompt_encoded), dim=-1)
                inputs = (pooled, encoded, layer)
                query_pool = torch.cat((pooled, encoded), dim=-1)
            if self.uses_scores:
                raw = router_logits[:, t]
                second = router_bias[:, t] if self.raw_bias else torch.sqrt(F.softplus(raw)) + router_bias[:, t]
                values = torch.stack((raw, second), dim=-1)
                if self.fixed_router:
                    router_features = (values - self.router_mean.unsqueeze(0).unsqueeze(2)) / self.router_std.unsqueeze(0).unsqueeze(2)
                else:
                    normalized = []
                    for value in (raw, second):
                        centered = value - value.mean(dim=-1, keepdim=True)
                        deviation = centered.square().mean(dim=-1, keepdim=True)
                        normalized.append(centered * torch.rsqrt(deviation + 1e-6))
                    router_features = torch.stack(normalized, dim=-1)
                router_pool = torch.softmax(raw, dim=-1) @ self.expert_embedding.weight
                inputs = (pooled, router_pool, layer)
            update = self.gru(torch.cat(inputs, dim=-1).reshape(batch * layers, -1),
                              hidden.reshape(batch * layers, self.hidden)).reshape(batch, layers, self.hidden)
            hidden = update
            query = self.query(self.next_query, hidden[:, :-1], layer_ids[1:], 0, query_pool[:, :-1])
            next_layers.append(query @ self.expert_embedding.weight.T + self.next_bias[0, 1:])
            query = self.query(self.next_query, hidden, layer_ids, 1, query_pool)
            next_token = query @ self.expert_embedding.weight.T + self.next_bias[1]
            if self.uses_scores:
                next_token = next_token + torch.einsum('blef,lf->ble', router_features, self.router_next)
            next_tokens.append(next_token)
            if include_reuse:
                step = t + 1
                if step // 32 != t // 32:
                    heat32 = heat32 * .5
                if step // 256 != t // 256:
                    heat256 = heat256 * .5
                age = torch.where(last < 0, torch.full_like(last, 1000), step - last)
                features = torch.stack((torch.log1p(age.float()) / 7, torch.log1p(gap.float()) / 7,
                                        torch.log1p(heat32) / 4, torch.log1p(heat256) / 6,
                                        torch.log1p(count) / 6, (last < 0).float()), dim=-1)
                h = hidden.unsqueeze(2).expand(-1, -1, len(HORIZONS), -1)
                pe = query_pool.unsqueeze(2).expand(-1, -1, len(HORIZONS), -1)
                le = self.layer_embedding.weight.view(1, layers, 1, self.width).expand(batch, -1, len(HORIZONS), -1)
                he = self.horizon_embedding.weight.view(1, 1, len(HORIZONS), self.width).expand(batch, layers, -1, -1)
                query = self.reuse_query(torch.cat((h, pe, le, he), dim=-1))
                history_score = self.reuse_history(features).permute(0, 1, 3, 2)
                reuse_score = query @ self.expert_embedding.weight.T + self.reuse_bias.permute(1, 0, 2) + history_score
                if self.uses_scores:
                    reuse_score = reuse_score + torch.einsum('blef,lhf->blhe', router_features, self.router_reuse)
                reuse.append(reuse_score)
                previous = last.gather(-1, ids.clamp_min(0))
                old_gap = gap.gather(-1, ids.clamp_min(0))
                changed = valid & (previous >= 0)
                gap.scatter_(-1, ids.clamp_min(0), torch.where(changed, step - previous, old_gap))
                last.scatter_(-1, ids.clamp_min(0), torch.where(valid, torch.full_like(previous, step), previous))
                used = valid.to(count.dtype)
                count.scatter_add_(-1, ids.clamp_min(0), used)
                heat32.scatter_add_(-1, ids.clamp_min(0), used)
                heat256.scatter_add_(-1, ids.clamp_min(0), used)
        result = {'next_layer': torch.stack(next_layers, dim=1), 'next_token': torch.stack(next_tokens, dim=1),
                  'hidden': hidden}
        if include_reuse:
            result['reuse'] = torch.stack(reuse, dim=1)
        return result


class ScoreRecurrentPolicy(TinyRecurrentPolicy):
    def __init__(self, layers, experts, width=16, hidden=32, feature_mode='raw_bias_fixed'):
        super().__init__(layers, experts, width, hidden)
        self.uses_scores = True
        self.feature_mode = feature_mode
        self.raw_bias = feature_mode.startswith('raw_bias')
        self.fixed_router = feature_mode == 'raw_bias_fixed'
        if feature_mode not in ('biased', 'raw_bias', 'raw_bias_fixed'):
            raise ValueError('unknown router feature mode')
        self.gru = nn.GRUCell(3 * width, hidden)
        self.router_reuse = nn.Parameter(torch.zeros(layers, len(HORIZONS), 2))
        self.router_next = nn.Parameter(torch.zeros(layers, 2))
        if self.fixed_router:
            self.register_buffer('router_mean', torch.zeros(layers, 2))
            self.register_buffer('router_std', torch.ones(layers, 2))

    def load_selected_id_state(self, state):
        weights = dict(state)
        old = weights['gru.weight_ih']
        if old.shape != (3 * self.hidden, 2 * self.width):
            raise ValueError('selected-ID checkpoint geometry mismatch')
        expanded = torch.zeros(3 * self.hidden, 3 * self.width)
        expanded[:, :self.width] = old[:, :self.width]
        expanded[:, 2 * self.width:] = old[:, self.width:]
        weights['gru.weight_ih'] = expanded
        incompatible = self.load_state_dict(weights, strict=False)
        missing = {'router_reuse', 'router_next'} | ({'router_mean', 'router_std'} if self.fixed_router else set())
        if incompatible.unexpected_keys or set(incompatible.missing_keys) != missing:
            raise ValueError('selected-ID checkpoint does not match the score model')


class ContextRecurrentPolicy(TinyRecurrentPolicy):
    def __init__(self, layers, experts, context_dimensions=16, prompt_dimensions=56, width=16, hidden=32):
        super().__init__(layers, experts, width, hidden)
        self.uses_context = True
        self.context_dimensions, self.prompt_dimensions = context_dimensions, prompt_dimensions
        self.context_input = nn.Linear(context_dimensions, width, bias=False)
        self.prompt_input = nn.Linear(prompt_dimensions, width, bias=False)
        self.gru = nn.GRUCell(4 * width, hidden)
        self.next_query = nn.Linear(hidden + 5 * width, width)
        self.reuse_query = nn.Linear(hidden + 5 * width, width)
        self.register_buffer('context_mean', torch.zeros(layers, context_dimensions))
        self.register_buffer('context_std', torch.ones(layers, context_dimensions))
        self.register_buffer('prompt_mean', torch.zeros(prompt_dimensions))
        self.register_buffer('prompt_std', torch.ones(prompt_dimensions))


def multihot(ids, experts):
    valid = ids >= 0
    out = torch.zeros((*ids.shape[:-1], experts), dtype=torch.float32, device=ids.device)
    return out.scatter(-1, ids.clamp_min(0), valid.to(torch.float32))


def loss_for(output, ids, before, distances, positive_weight, resets=None):
    experts = output['next_token'].shape[-1]
    targets = multihot(ids, experts)
    weight = torch.tensor(positive_weight, dtype=torch.float32, device=ids.device)
    next_layer = F.binary_cross_entropy_with_logits(output['next_layer'][:, :-1], targets[:, 1:, 1:], pos_weight=weight)
    next_token_values = F.binary_cross_entropy_with_logits(output['next_token'][:, :-1], targets[:, 1:], pos_weight=weight,
                                                           reduction='none')
    if resets is None:
        next_token = next_token_values.mean()
    else:
        valid = (~resets[:, 1:]).view(ids.shape[0], ids.shape[1] - 1, 1, 1).to(next_token_values.dtype)
        next_token = (next_token_values * valid).sum() / (valid.sum() * ids.shape[2] * experts).clamp_min(1)
    horizon = torch.tensor(HORIZONS, device=ids.device).view(1, 1, 1, len(HORIZONS), 1)
    reuse_target = (distances.unsqueeze(-2) <= horizon).to(torch.float32)
    if resets is None:
        reuse = F.binary_cross_entropy_with_logits(output['reuse'], reuse_target, pos_weight=weight)
    else:
        cumulative = torch.cumsum(resets.to(torch.int32), dim=1)
        valid = []
        for distance in HORIZONS:
            indices = torch.clamp(torch.arange(ids.shape[1], device=ids.device) + distance, max=ids.shape[1] - 1)
            valid.append(cumulative.index_select(1, indices) == cumulative)
        valid = torch.stack(valid, dim=2).to(output['reuse'].dtype)
        values = F.binary_cross_entropy_with_logits(output['reuse'], reuse_target, pos_weight=weight, reduction='none')
        reuse = (values * valid[:, :, None, :, None]).sum() / (valid.sum() * ids.shape[2] * experts).clamp_min(1)
    return next_layer + next_token + .5 * reuse, {'next_layer_loss': float(next_layer.detach()),
                                                   'next_token_loss': float(next_token.detach()), 'reuse_loss': float(reuse.detach())}


def prediction_counts(logits, target_ids, before, fixed):
    """Top-k hits after removing fixed VRAM experts; file targets are the potential RAM prefetch misses."""
    target = multihot(target_ids, logits.shape[-1]).bool()
    files = multihot(target_ids.masked_fill(before != 3, -1), logits.shape[-1]).bool()
    result = {}
    for k in (1, 2, 4, 8):
        chosen = torch.zeros_like(target, dtype=torch.bool)
        top = logits.masked_fill(fixed, -torch.inf).topk(k, dim=-1).indices
        chosen.scatter_(-1, top, True)
        result[f'top{k}'] = {'predictions': int(chosen.sum()), 'hits': int((chosen & target).sum()),
                             'actual': int(target.sum()), 'file_hits': int((chosen & files).sum()),
                             'file_total': int(files.sum())}
    return result


def merge_counts(total, new):
    for name, counts in new.items():
        if name not in total:
            total[name] = dict(counts)
        else:
            for key, value in counts.items():
                total[name][key] += value


def finalize_counts(counts):
    out = {}
    for name, c in counts.items():
        out[name] = {**c, 'precision_pct': 100 * c['hits'] / max(c['predictions'], 1),
                     'recall_pct': 100 * c['hits'] / max(c['actual'], 1),
                     'file_precision_pct': 100 * c['file_hits'] / max(c['predictions'], 1),
                     'file_recall_pct': 100 * c['file_hits'] / max(c['file_total'], 1)}
    return out


def fixed_vram(rank, count):
    mask = torch.zeros(len(rank), len(rank[0]), dtype=torch.bool)
    for layer, row in enumerate(rank):
        mask[layer, torch.tensor(row[:count], dtype=torch.long)] = True
    return mask


def fixed_vram_tokens(rank, counts):
    return torch.stack([fixed_vram(rank, int(count)) for count in counts])


def load_task(record, profile=None):
    sequence = sequence_data.read_sequence(record['trace'])
    if record.get('router_valid') and record.get('turns'):
        sequence, _, _, _ = router_scores.dense_scores(record, sequence)
    ids = torch.from_numpy(sequence['expert_ids'].astype(np.int64)).unsqueeze(0)
    before = torch.from_numpy(sequence['before'].astype(np.int64)).unsqueeze(0)
    distance = sequence_data.next_use_distances(sequence['expert_ids'], sequence['experts'])
    distances = torch.from_numpy(distance.astype(np.int64)).unsqueeze(0)
    profile = record.get('profile') or profile
    if not profile:
        raise ValueError('give --profile or store a profile with every task')
    rank = trace_model.read_profile(profile, sequence['layers'], sequence['experts'])
    resets = torch.from_numpy(sequence['reset_before']).unsqueeze(0)
    active = sequence_data.active_vram_tokens(sequence, record['measurement'].get('vram_per_layer') or 15)
    fixed = fixed_vram_tokens(rank, active).unsqueeze(0)
    return sequence, ids, before, distances, resets, fixed


def router_normalization(records):
    total = None
    square = None
    count = 0
    for record in records:
        _, _, raw, bias = router_scores.dense_scores(record)
        values = np.stack((raw, bias), axis=-1)
        current = values.sum(axis=(0, 2), dtype=np.float64)
        current_square = np.square(values, dtype=np.float64).sum(axis=(0, 2), dtype=np.float64)
        total = current if total is None else total + current
        square = current_square if square is None else square + current_square
        count += raw.shape[0] * raw.shape[2]
    mean = total / count
    variance = np.maximum(square / count - mean * mean, 1e-12)
    return torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(np.sqrt(variance).astype(np.float32))


def score_inputs(record, sequence):
    _, _, raw, bias = router_scores.dense_scores(record, sequence)
    return (torch.from_numpy(raw).unsqueeze(0), torch.from_numpy(bias).unsqueeze(0))


def context_inputs(record, sequence, tokenizer):
    import context_features
    traced, _, _, projection, prompt, metadata = context_features.causal_context(record, tokenizer)
    if not np.array_equal(traced['tokens'], sequence['tokens']):
        raise ValueError('context/trace token alignment mismatch')
    return traced, torch.from_numpy(projection).unsqueeze(0), torch.from_numpy(prompt).unsqueeze(0)


def context_normalization(records, tokenizer):
    projection_sum = projection_square = prompt_sum = prompt_square = None
    count = 0
    for record in records:
        import context_features
        _, _, _, projection, prompt, _ = context_features.causal_context(record, tokenizer)
        values = [projection, prompt]
        sums = [value.sum(axis=0, dtype=np.float64) for value in values]
        squares = [np.square(value, dtype=np.float64).sum(axis=0, dtype=np.float64) for value in values]
        if projection_sum is None:
            projection_sum, prompt_sum = sums
            projection_square, prompt_square = squares
        else:
            projection_sum += sums[0]
            prompt_sum += sums[1]
            projection_square += squares[0]
            prompt_square += squares[1]
        count += len(prompt)
    if not count:
        raise ValueError('context normalization needs training records')
    means = [value / count for value in (projection_sum, prompt_sum)]
    deviations = [np.sqrt(np.maximum(square / count - mean * mean, 1e-8)) for square, mean in
                  zip((projection_square, prompt_square), means)]
    return [torch.from_numpy(value.astype(np.float32)) for value in (*means, *deviations)]


def export_json(model, path):
    values = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    if any(not np.isfinite(value).all() for value in values.values()):
        raise ValueError('refusing to export non-finite recurrent weights')
    document = {'format': 1, 'type': 'tiny_routing_context_gru' if model.uses_context else
                ('tiny_routing_raw_bias_gru' if model.raw_bias else 'tiny_routing_score_gru') if model.uses_scores else 'tiny_routing_gru',
                'layers': model.layers, 'experts': model.experts, 'router_feature_mode': model.feature_mode if model.uses_scores else None,
                'width': model.width, 'hidden': model.hidden, 'horizons': HORIZONS,
                'parameters': sum(p.numel() for p in model.parameters()),
                'weights': {name: value.tolist() for name, value in values.items()}}
    Path(path).write_text(json.dumps(document, separators=(',', ':')) + '\n')


def save_checkpoint(model, args, path):
    torch.save({'config': vars(args), 'layers': model.layers, 'experts': model.experts, 'width': model.width,
                'hidden': model.hidden, 'uses_scores': model.uses_scores, 'uses_context': model.uses_context,
                'context_dimensions': getattr(model, 'context_dimensions', 0),
                'prompt_dimensions': getattr(model, 'prompt_dimensions', 0),
                'router_feature_mode': model.feature_mode if model.uses_scores else None,
                'state_dict': model.state_dict()}, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--profile', help='expert profile override for older manifests that do not record one')
    ap.add_argument('--output', required=True)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--width', type=int, default=16)
    ap.add_argument('--hidden', type=int, default=32)
    ap.add_argument('--learning-rate', type=float, default=1e-3)
    ap.add_argument('--positive-weight', type=float, default=4.0)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--scores', action='store_true', help='add full-router pooled recurrence and normalized raw/biased score features')
    ap.add_argument('--context', action='store_true', help='add bounded router-input projections and current-request features')
    ap.add_argument('--init-model', help='optional compatible checkpoint; a selected-ID checkpoint exactly initializes the score arm')
    ap.add_argument('--train-limit', type=int)
    ap.add_argument('--validation-limit', type=int)
    ap.add_argument('--allow-partial', action='store_true')
    args = ap.parse_args()
    if min(args.epochs, args.width, args.hidden, args.threads) < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        ap.error('epochs, width, hidden, threads, and learning rate must be positive')
    if args.context and args.scores:
        ap.error('the first context arm is separate from the router-score arm')
    if args.context and args.init_model:
        ap.error('context training starts from its declared random initialization, not a baseline checkpoint')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    corpus = Path(args.corpus)
    manifest_raw = (corpus / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest.get('status') != 'complete' and not args.allow_partial:
        ap.error('corpus capture is not complete; use --allow-partial only for pipeline smoke tests')
    splits = {name: [t for t in manifest['tasks'] if t['status'] == 'ok' and t['split'] == name]
              for name in ('train', 'validation')}
    if args.train_limit:
        splits['train'] = splits['train'][:args.train_limit]
    if args.validation_limit:
        splits['validation'] = splits['validation'][:args.validation_limit]
    if not splits['train'] or not splits['validation']:
        ap.error('need at least one completed train and validation task')
    if (args.scores or args.context) and any(not t.get('router_valid') or t.get('router_capped') or t.get('trace_capped')
                                             for t in splits['train'] + splits['validation']):
        ap.error('score/context training needs uncapped, parity-valid router and tier traces')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    first = sequence_data.read_sequence(splits['train'][0]['trace'])
    tokenizer = None
    if args.context:
        import capture
        _, tokenizer, _ = capture.tokenizer_for(manifest['model'])
    if args.context:
        model = ContextRecurrentPolicy(first['layers'], first['experts'], 16, 56, args.width, args.hidden)
    else:
        policy = ScoreRecurrentPolicy if args.scores else TinyRecurrentPolicy
        model = policy(first['layers'], first['experts'], args.width, args.hidden)
    if args.context:
        mean, prompt_mean, deviation, prompt_deviation = context_normalization(splits['train'], tokenizer)
        with torch.no_grad():
            model.context_mean.copy_(mean)
            model.context_std.copy_(deviation)
            model.prompt_mean.copy_(prompt_mean)
            model.prompt_std.copy_(prompt_deviation)
    if args.scores and model.fixed_router:
        mean, std = router_normalization(splits['train'])
        with torch.no_grad():
            model.router_mean.copy_(mean)
            model.router_std.copy_(std)
    initial_sha = None
    if args.init_model:
        initial_raw = Path(args.init_model).read_bytes()
        initial_sha = hashlib.sha256(initial_raw).hexdigest()
        initial = torch.load(args.init_model, map_location='cpu', weights_only=True)
        initial_scores = initial.get('uses_scores', False)
        if initial_scores and not args.scores:
            ap.error('cannot initialize a selected-ID arm from a score-dependent checkpoint')
        if initial_scores and initial.get('router_feature_mode', 'biased') != model.feature_mode:
            ap.error('score checkpoint feature mode does not match the requested model')
        if args.scores and not initial_scores:
            model.load_selected_id_state(initial['state_dict'])
        else:
            model.load_state_dict(initial['state_dict'])
        save_checkpoint(model, args, out / 'epoch-0.pt')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    report = {'scope': 'Experimental recurrent policy; no test-split evaluation or universal claim',
              'corpus_manifest_sha256': hashlib.sha256(manifest_raw).hexdigest(),
              'model_id': manifest.get('model_id'), 'capture_engine_sha256': manifest.get('engine_sha256'),
              'config': vars(args), 'parameters': sum(p.numel() for p in model.parameters()),
              'initial_model': args.init_model, 'initial_model_sha256': initial_sha,
              'router_feature_mode': model.feature_mode if model.uses_scores else None,
              'context_dimensions': model.context_dimensions if model.uses_context else 0,
              'prompt_dimensions': model.prompt_dimensions if model.uses_context else 0,
              'train_tasks': [eviction.task_slug(t) for t in splits['train']],
              'validation_tasks': [eviction.task_slug(t) for t in splits['validation']], 'epochs': []}
    def model_inputs(record, sequence):
        scores = score_inputs(record, sequence) if args.scores else (None, None)
        if args.context:
            _, projected, prompt = context_inputs(record, sequence, tokenizer)
            context = (projected, prompt)
        else:
            context = (None, None)
        return (*scores, *context)

    best_loss = math.inf
    for epoch in range(args.epochs):
        started = time.time()
        model.train()
        order = list(splits['train'])
        random.shuffle(order)
        train_loss = 0.0
        for index, record in enumerate(order, 1):
            sequence, ids, before, distances, resets, _ = load_task(record, args.profile)
            optimizer.zero_grad(set_to_none=True)
            output = model(ids, True, resets, *model_inputs(record, sequence))
            loss, _ = loss_for(output, ids, before, distances, args.positive_weight, resets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.detach())
            print(f'epoch {epoch + 1} train {index}/{len(order)} loss {float(loss.detach()):.6f}', flush=True)
        model.eval()
        validation_loss = 0.0
        next_layer_counts, next_token_counts = {}, {}
        with torch.no_grad():
            for record in splits['validation']:
                sequence, ids, before, distances, resets, fixed = load_task(record, args.profile)
                output = model(ids, True, resets, *model_inputs(record, sequence))
                loss, _ = loss_for(output, ids, before, distances, args.positive_weight, resets)
                validation_loss += float(loss.detach())
                merge_counts(next_layer_counts, prediction_counts(output['next_layer'][:, :-1], ids[:, 1:, 1:],
                                                                  before[:, 1:, 1:], fixed[:, 1:, 1:]))
                valid_next = ~resets[:, 1:]
                merge_counts(next_token_counts, prediction_counts(output['next_token'][:, :-1][valid_next], ids[:, 1:][valid_next],
                                                                  before[:, 1:][valid_next], fixed[:, 1:][valid_next]))
        entry = {'epoch': epoch + 1, 'seconds': time.time() - started,
                 'train_loss_per_task': train_loss / len(order), 'validation_loss_per_task': validation_loss / len(splits['validation']),
                 'next_layer': finalize_counts(next_layer_counts), 'next_token': finalize_counts(next_token_counts)}
        report['epochs'].append(entry)
        save_checkpoint(model, args, out / 'last.pt')
        save_checkpoint(model, args, out / f'epoch-{epoch + 1}.pt')
        if entry['validation_loss_per_task'] < best_loss:
            best_loss = entry['validation_loss_per_task']
            save_checkpoint(model, args, out / 'best-loss.pt')
            export_json(model, out / 'best-loss.json')
            export_binary(model, out / 'best-loss.rmodel')
        (out / 'training-report.json').write_text(json.dumps(report, indent=2) + '\n')
        print('validation', json.dumps(entry), flush=True)
    print('TRAIN_DONE', out, 'validation replay is required before test evaluation or runtime use', flush=True)


if __name__ == '__main__':
    main()
