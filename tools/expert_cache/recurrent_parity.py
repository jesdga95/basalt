#!/usr/bin/env python3
"""Export a recurrent/context-residual model and expected eviction scores for C++ parity."""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

import capture
import recurrent
import recurrent_replay
import router_scores
import sequence_data
import trace_model

HEADER = struct.Struct('<8sIIIII')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--adapter', required=True, help='exported context residual adapter; produces model format and parity version 6/5')
    ap.add_argument('--runtime', required=True, help='native reference runtime to place in the package')
    ap.add_argument('--record', help='full capture record JSON, required by a context checkpoint')
    ap.add_argument('--trace', required=True)
    ap.add_argument('--router-trace', help='matching parity-valid score trace, required by a score checkpoint')
    ap.add_argument('--output', required=True)
    ap.add_argument('--tokens', type=int, default=40)
    args = ap.parse_args()
    if args.tokens < 1:
        ap.error('tokens must be positive')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = recurrent_replay.load_model(args.checkpoint)
    record = json.loads(Path(args.record).read_text()) if args.record else None
    if model.uses_context:
        if record is None or Path(record['trace']).resolve() != Path(args.trace).resolve():
            ap.error('context checkpoints need --record matching --trace')
    elif args.record:
        ap.error('--record is only for a context checkpoint')
    sequence = sequence_data.read_sequence(args.trace)
    ids = sequence['expert_ids'][:args.tokens].astype(np.int64)
    torch_ids = recurrent.torch.from_numpy(ids).unsqueeze(0)
    resets = sequence['reset_before'][:len(ids)]
    torch_resets = recurrent.torch.from_numpy(resets).unsqueeze(0)
    raw = bias = None
    if model.uses_scores:
        if not args.router_trace:
            ap.error('score checkpoints need --router-trace')
        score_record = {'trace': args.trace, 'router_trace': args.router_trace}
        score_record.update(capture.measure_router(score_record))
        if not score_record['router_valid']:
            ap.error('router trace does not reproduce the tier selection')
        _, _, raw, bias = router_scores.dense_scores(score_record, sequence)
        raw, bias = raw[:len(ids)], bias[:len(ids)]
        score_input = (recurrent.torch.from_numpy(raw).unsqueeze(0), recurrent.torch.from_numpy(bias).unsqueeze(0))
    else:
        if args.router_trace:
            ap.error('a selected-ID/context checkpoint cannot consume --router-trace')
        score_input = (None, None)
    context_input = (None, None)
    projected = prompt = None
    if model.uses_context:
        sequence, projected, prompt = recurrent.context_inputs(record, sequence, model._tokenizer)
        projected, prompt = projected[:, :len(ids)], prompt[:, :len(ids)]
        context_input = (projected, prompt)
    with recurrent.torch.no_grad():
        output = model(torch_ids, True, torch_resets, *score_input, *context_input)
    base_reuse = output['reuse'].sigmoid()[0].numpy()
    adapter_hash = None
    if args.adapter:
        import gradient_replay
        import online_features
        adapter_path = Path(args.adapter)
        adapter = recurrent.torch.load(adapter_path, map_location='cpu', weights_only=True)
        adapter_hash = hashlib.sha256(adapter_path.read_bytes()).hexdigest()
        residual = gradient_replay.ResidualAdapter(hidden=adapter['hidden'])
        residual.load_state_dict(adapter['state_dict'])
        view = gradient_replay.AdapterView(online_features.FeatureView(record, model._tokenizer), base_reuse)
        scores = np.empty((len(ids), sequence['layers'], sequence['experts']), dtype=np.float64)
        experts = np.arange(sequence['experts'], dtype=np.int64)
        for token in range(len(ids)):
            for layer in range(sequence['layers']):
                features = view.features(token, layer, experts, home=2)
                scores[token, layer] = recurrent_replay.eviction_scores(residual.predict(features), 0)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'policies' / 'gru_residual'))
        import training
        export = training.write_package(model, adapter_path, out / 'package', args.runtime)
        model_path = Path(export['model'])
    else:
        scores = recurrent_replay.eviction_scores(base_reuse[:len(ids)], 2)
        model_path = out / 'model.rmodel'
        recurrent.export_binary(model, model_path)
    parity_path = out / 'parity.bin'
    parity_version = 5 if args.adapter else 4 if model.uses_context else 3 if model.uses_scores else 2
    with parity_path.open('wb') as f:
        f.write(HEADER.pack(b'BSRPAR01', parity_version, sequence['layers'], sequence['experts'], len(ids), ids.shape[2]))
        if args.adapter:
            main = record['measurement']['homes']['main']
            vram = record['measurement'].get('vram_per_layer', 15)
            rank = trace_model.read_profile(record['profile'], sequence['layers'], sequence['experts'])
            f.write(struct.pack('<ii', main, vram))
            f.write(np.asarray(rank, dtype=np.int32).astype('<i4').tobytes())
        for token in range(len(ids)):
            f.write(ids[token].astype('<i4').tobytes())
            f.write(struct.pack('<B', bool(resets[token])))
            if model.uses_scores:
                f.write(raw[token].astype('<f4').tobytes())
                f.write(bias[token].astype('<f4').tobytes())
            if model.uses_context:
                f.write(projected[0, token].numpy().astype('<f4').tobytes())
                f.write(prompt[0, token].numpy().astype('<f4').tobytes())
            f.write(scores[token].astype('<f8').tobytes())
    report = {'checkpoint': args.checkpoint, 'checkpoint_sha256': hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
              'adapter': args.adapter, 'adapter_sha256': adapter_hash, 'record': args.record,
              'trace': args.trace, 'model': str(model_path), 'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
              'parity': str(parity_path), 'parity_version': parity_version,
              'router_trace': args.router_trace if model.uses_scores else None,
              'tokens': len(ids), 'layers': sequence['layers'], 'experts': sequence['experts'],
              'routed_per_layer': ids.shape[2], 'reset_tokens': int(resets.sum()),
              'command': f'expert_policy_parity_test {out / "package"} {parity_path}'}
    (out / 'parity.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['command'])


if __name__ == '__main__':
    main()
