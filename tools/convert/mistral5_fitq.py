"""NemoChonk Nano FITQ v1 import for the existing Mistral 5 pack ABI.

Use the upstream reader2 for file validation and non-expert tensors. Expert
matrices are unpacked on the conversion GPU, one at a time. See FITQ 1.0
FORMAT.md sections 5-7. This is a lossy conversion, not a new runtime type.
"""
import json
import math
from pathlib import Path

import numpy as np

import checkpoint_mistral5 as M
from model_sections import ConvertError


def layer_map(pattern):
    # FITQ groups the optional feed-forward sublayer into its preceding mixer.
    result = []
    layer = -1
    for op in pattern:
        if op in 'M*':
            layer += 1
        if layer < 0 or op not in 'M*-E':
            raise ConvertError('invalid FITQ mixer pattern')
        result.append(layer)
    return result


def _hadamard(x, block):
    import torch
    shape = x.shape
    h = 1
    while h < block:
        a, b = x.reshape(-1, 2, h).unbind(1)
        x = torch.stack((a + b, a - b), 1)
        h *= 2
    return x.reshape(shape) / math.sqrt(block)


def unrotate(x, bi, bo, si, so):
    x = x.double()
    if bi > 1:
        x = _hadamard(x, bi) * si
    if bo > 1:
        x = (_hadamard(x.T.contiguous(), bo) * so).T.contiguous()
    return x.float()


def mxfp4(x):
    """Round 32-value blocks to E2M1 (nearest even), in ggml type 39 order."""
    import torch
    x = x.reshape(-1, 32)
    if not torch.isfinite(x).all():
        raise ConvertError('non-finite expert weight')
    a = x.abs()
    exp = (a.amax(1, keepdim=True) / 6).log2().ceil().clamp(-126, 127)
    v = a / exp.exp2()
    # E2M1 steps are 0.5 below 2, 1 through 4, then 2.
    q = torch.where(v < 2, (v * 2).round(), torch.where(v < 4, v.round() + 2, (v / 2).round() + 4))
    q = q.clamp_max(7).byte() | ((x < 0).byte() << 3)
    return torch.cat(((exp + 127).byte(), q[:, :16] | (q[:, 16:] << 4)), 1).cpu().numpy().tobytes()


class Decoder:
    def __init__(self, reader, device):
        import torch
        self.reader = reader
        self.device = device
        self.k = torch.tensor([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED],
                              dtype=torch.int64, device=device).int().repeat(16)
        self.windows = {}

    def part(self, key, field, dtype):
        import torch
        return torch.from_numpy(self.reader.part(key, field).view(dtype).copy()).to(self.device)

    def signs(self, key, field, count):
        import torch
        bits = np.unpackbits(self.reader.part(key, field), bitorder='little', count=count)
        return torch.from_numpy(1 - 2 * bits.astype(np.int8)).to(self.device)

    def matrix(self, key):
        import torch
        r = self.reader.tensors[key]
        rows, cols = r['shape']
        step = r['kS']
        # Each 16x16 tile contains 64 overlapping circular 32-bit windows.
        width = step * 2
        if step not in self.windows:
            start = ((torch.arange(1, 65, device=self.device) * step - 32) % (32 * width))
            self.windows[step] = start // 32, (start // 32 + 1) % width, (start % 32).int()
        j, nxt, shift = self.windows[step]
        w = self.part(key, 'streams', '<i4').reshape(-1, width)
        lo = (w[:, nxt].long() & 0xffffffff) >> (32 - shift)
        a = ((w[:, j] << shift) | lo.int()) * self.k
        q = ((a & (0x87878787 - (1 << 32))) * 17 + a).contiguous().view(torch.uint8)
        q = q.reshape(rows // 16, cols // 16, 16, 16).transpose(1, 2).reshape(rows, cols)
        x = (q.float() - r['centre']) * r['unit'] * self.part(key, 's_row', '<f2').float()[:, None]
        si = self.signs(r['sign_in'], 'bits', cols) if r['rot_in'] > 1 else None
        so = self.signs(key, 'out_signs', rows) if r['rot_out'] > 1 else None
        return unrotate(x, r['rot_in'], r['rot_out'], si, so)


class Checkpoint(M.Checkpoint):
    def __init__(self, directory):
        try:
            from fitq_read import FitqFile, Refused
            import torch
        except ImportError as e:
            raise ConvertError(f'FITQ needs PyTorch and Morrowmake/fitq reader2 on PYTHONPATH: {e}') from e
        self.dir = Path(directory)
        try:
            self.reader = FitqFile(str(self.dir))
        except Refused as e:
            raise ConvertError(str(e)) from e
        self.files = [Path(self.reader.path)]
        model = self.reader.meta.get('model', {})
        if model.get('model_type') != 'nemochonk' or model.get('mtp') is not False or self.reader.meta.get('partial'):
            raise ConvertError('expected a complete NemoChonk FITQ checkpoint without MTP')
        if not {'params.json', 'tekken.json'} <= self.reader.source_files.keys():
            raise ConvertError('FITQ must bind params.json and tekken.json')
        self.params = json.loads((self.dir / 'params.json').read_text(encoding='utf-8'))
        self.params.pop('mtp', None)  # release config describes the omitted drafter
        self.layers = layer_map(self.params['hybrid_layer_pattern'])
        if self.layers[-1] + 1 != model['layers']:
            raise ConvertError('FITQ mixer count mismatch')
        self.decoder = Decoder(self.reader, 'cuda' if torch.cuda.is_available() else 'cpu')

    def key(self, name):
        if not name.startswith('layers.'):
            return name
        _, i, suffix = name.split('.', 2)
        return f'layers.{self.layers[int(i)]}.{suffix}'

    def need(self, name, dtype, shape=None):
        r = self.reader.tensors.get(self.key(name))
        if (not r or r['kind'] not in ('exact', 'plain8', 'int8row', 'packedrow', 'packed')
                or (shape is not None and r['shape'] != list(shape))):
            raise ConvertError(f'{name}: missing or incompatible FITQ tensor, expected {shape}')

    def values(self, name, rows=None):
        x = self.reader.decode(self.key(name))[2]
        if rows is not None:
            x = x[slice(*rows)]
        if not np.isfinite(x).all():
            raise ConvertError(f'{name}: non-finite FITQ values')
        return x

    def raw(self, name):
        import torch
        x = torch.from_numpy(self.values(name).copy()).bfloat16()
        if not torch.isfinite(x).all():
            raise ConvertError(f'{name}: FITQ values overflow BF16')
        return x.view(torch.int16).numpy().tobytes()


class Plan(M.Plan):
    def mx(self, name, srcs, rows, cols, own=False):
        super().mx(name, srcs, rows, cols, own=True)

    def mx_chunks(self, spec):
        for name in spec[1]:
            for _, _, x in self.ck.reader.chunks(self.ck.key(name)):
                # reader2 yields flattened exact tensors but 2-D quantized chunks.
                yield M.mxfp8_scaled(x.reshape(-1, spec[3]), None)


class Experts(M.Experts):
    def __init__(self, ck, g):
        self.ck, self.g = ck, g
        if g.latent % 32 or g.ff_exp % 32 or g.n_expert != ck.reader.meta.get('num_experts'):
            raise ConvertError('incompatible FITQ expert geometry')
        self.blob_bytes = g.ff_exp * g.latent // 32 * 34
        self.layers = [(i, i * self.blob_bytes * g.n_expert, self.blob_bytes) for i in range(len(g.moe))]
        self.total = self.blob_bytes * g.n_expert * len(g.moe)
        for key, shape in self.matrices():
            r = ck.reader.tensors.get(key)
            if not r or r['shape'] != shape or r['kind'] != 'packed' or r['code'] not in ('t2', 't2p5', 't3'):
                raise ConvertError(f'{key}: expected a t2/t2p5/t3 FITQ expert of shape {shape}')

    def matrices(self):
        g = self.g
        for i in g.moe:
            for e in range(g.n_expert):
                prefix = self.ck.key(f'layers.{i}.experts.{e}.')
                yield prefix + 'gate_up', [g.ff_exp, g.latent]
                yield prefix + 'down', [g.latent, g.ff_exp]

    def chunks(self):
        for key, _ in self.matrices():
            yield mxfp4(self.ck.decoder.matrix(key))
