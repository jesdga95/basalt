"""Reference training behavior for the gru-residual-v1 policy package."""
import hashlib
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def train_base(options):
    import recurrent
    sys.argv = ['recurrent.py', '--corpus', options['corpus'], '--output', options['output'],
                '--context', '--epochs', str(options.get('epochs', 5)), '--threads', str(options.get('threads', 8))]
    if options.get('profile'):
        sys.argv += ['--profile', options['profile']]
    recurrent.main()
    return {'mode': 'frozen_context', 'output': options['output'],
            'next': 'select a checkpoint with whole-request validation replay before residual training or export'}


def load_base(options):
    import capture
    import recurrent_replay as replay
    corpus = Path(options['corpus']).resolve()
    manifest = json.loads((corpus / 'manifest.json').read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('training requires a complete baseline corpus')
    _, tokenizer, _ = capture.tokenizer_for(manifest['model'])
    model = replay.load_model(options['checkpoint'])
    if not model.uses_context:
        raise ValueError('the base checkpoint must be a context model')
    model._tokenizer = tokenizer
    records = [task for task in manifest['tasks'] if task['status'] == 'ok' and task['split'] == 'train']
    if not records:
        raise ValueError('no training records')
    return model, records, tokenizer, replay


def write_package(model, adapter, output, runtime):
    import recurrent
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = recurrent.export_residual_binary(model, adapter, output / 'weights.rmodel')
    import torch
    adapter_state = torch.load(adapter, map_location='cpu', weights_only=True)
    residual_hidden = adapter_state['hidden']
    residual_scale = adapter_state['residual_scale']
    library = Path(runtime).stem if runtime else 'basalt_expert_policy_gru_residual'
    if runtime:
        shutil.copy2(runtime, output / Path(runtime).name)
    architecture = {
        'format': 1, 'name': 'gru-residual-v1', 'inputs': 'basalt.expert-cache.observations.v1',
        'geometry': {'layers': model.layers, 'experts': model.experts},
        'state': {'type': 'GRUCell', 'per_layer': True, 'width': model.width, 'hidden': model.hidden,
                  'inputs': ['mean_selected_expert_embedding', 'router_context_projection', 'prompt_features',
                             'layer_embedding']},
        'reuse_head': {'type': 'embedding_dot_plus_history', 'horizons': [1, 4, 16, 64],
                       'cumulative_probability': True},
        'residual': {'type': 'dense_relu_dense_tanh_logit', 'input_features': 128, 'hidden': residual_hidden,
                             'scale': residual_scale},
        'eviction': {'objective': 'inverse_expected_reuse_distance', 'tie_break': 'least_recently_used'},
        'tensor_file': {'magic': 'BSTGRU01', 'version': 6, 'dtype': 'float32', 'tensor_order': 'sorted_name'},
    }
    training = {
        'format': 1, 'module': 'training.py', 'entry_point': 'train',
        'base': {'context_dimensions': 16, 'prompt_dimensions': 56, 'width': model.width, 'hidden': model.hidden,
                 'optimizer': 'AdamW', 'learning_rate': 0.001, 'epochs': 5,
                 'loss': 'next_layer + next_token + 0.5 * multi_horizon_reuse'},
        'residual': {'optimizer': 'RMSprop', 'learning_rate': 0.001, 'alpha': 0.99,
                     'mode': 'dark_experience_replay', 'replay_capacity': 8192,
                     'replay_dtype': 'float16', 'reservoir': 'uniform',
                     'new_batch': 512, 'replay_ratio': 0.1, 'sample_stride': 16,
                     'pending_label_capacity': 524288, 'anchor_task_count': 2,
                     'reset_optimizer_on_source_change': True, 'runtime_online_learning': False},
        'evaluation': {'split_unit': 'whole_request', 'selection': 'held_out_reads_then_measured_model_cost',
                       'required_before_adoption': ['greedy_identity', 'cold_ABBA', 'resource_bounds']},
    }
    manifest = {'format': 1,
                'runtime': {'abi': '1', 'library': library, 'weights': 'weights.rmodel'},
                'architecture': {'name': 'gru-residual-v1', 'definition': 'architecture.json'},
                'training': {'definition': 'training.json'}}
    for name, value in [('architecture.json', architecture), ('training.json', training), ('policy.json', manifest)]:
        (output / name).write_text(json.dumps(value, indent=2) + '\n')
    shutil.copy2(__file__, output / 'training.py')
    report.update({'runtime_library': library, 'runtime_sha256': digest(output / Path(runtime).name) if runtime else None,
                   'architecture_sha256': digest(output / 'architecture.json'),
                   'training_sha256': digest(output / 'training.json')})
    (output / 'package-report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def train_residual(options):
    if not options.get('adaptation_corpus'):
        raise ValueError('residual training needs --adaptation-corpus')
    import gradient_replay
    import online_features
    model, baseline, tokenizer, replay = load_base(options)
    adaptation_path = Path(options['adaptation_corpus']).resolve()
    manifest_raw = (adaptation_path / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest.get('status') != 'complete':
        raise ValueError('residual training requires a complete adaptation corpus')
    stream = [task for task in manifest['tasks'] if task['status'] == 'ok' and task['split'] == 'train']
    if options.get('tasks'):
        selected = set(options['tasks'].split(','))
        stream = [task for task in stream if task['id'] in selected]
    if not stream:
        raise ValueError('no adaptation training tasks')
    hardware = replay.HardwareModel(baseline)
    learner = gradient_replay.GradientLearner(mode='der', optimizer='rmsprop', learning_rate=0.001,
                                             new_batch=512, replay_batch=56, replay_capacity=8192)
    output = Path(options['output'])
    if output.exists():
        raise ValueError('residual output must be new; no implicit training-state resume')
    output.mkdir(parents=True)
    anchors = []
    for record in baseline[:2]:
        base = online_features.FeatureView(record, tokenizer)
        prediction = replay.predict(model, record)
        view = gradient_replay.AdapterView(base, prediction[1]['reuse'])
        rows = list(itertools.islice(view.delayed_updates(stride=16), 4096))
        if not rows:
            raise ValueError('anchor task has no resolved labels')
        anchors.append((np.stack([row[0] for row in rows]), np.asarray([row[1] for row in rows]),
                        np.asarray([row[2] for row in rows], dtype=np.float32)))
    results = []
    previous_kind = None
    for index, record in enumerate(stream):
        started = time.time()
        base = online_features.FeatureView(record, tokenizer)
        prediction = replay.predict(model, record, include_timing=True)
        view = gradient_replay.AdapterView(base, prediction[1]['reuse'])
        fixed = replay.replay(record, hardware, prediction[:2], eviction_policy='recurrent')
        result = replay.replay(record, hardware, (base.sequence, {'candidate_reuse': view.candidate_provider(learner.model)}),
                               eviction_policy='recurrent')
        if index == 0 and result['demand_reads'] != fixed['demand_reads']:
            raise ValueError('zero-initialized adapter changed the frozen policy')
        before_anchor = [float(np.mean(learner.loss(*anchor))) for anchor in anchors]
        for x, horizon, target in view.delayed_updates(stride=16):
            learner.observe(x, horizon, target)
        learner.flush()
        after_anchor = [float(np.mean(learner.loss(*anchor))) for anchor in anchors]
        kind = record.get('online_kind', record.get('source'))
        if previous_kind is not None and kind != previous_kind:
            learner.reset_optimizer()
        previous_kind = kind
        results.append({'id': record['id'], 'fixed_reads': fixed['demand_reads'], 'candidate_reads': result['demand_reads'],
                        'anchor_before': before_anchor, 'anchor_after': after_anchor,
                        'model_overhead_ns': prediction[2], 'update_ns': learner.update_ns,
                        'seconds': time.time() - started, 'delayed': view.delayed_stats})
        with (output / 'stream.jsonl').open('a') as file:
            file.write(json.dumps(results[-1]) + '\n')
    adapter = output / 'adapter.pt'
    gradient_replay.export_residual_adapter(learner, options['checkpoint'], adapter, {
        'task_ids': [task['id'] for task in stream],
        'capture_manifest_sha256': hashlib.sha256(manifest_raw).hexdigest(),
        'optimizer': 'rmsprop', 'learning_rate': 0.001, 'new_batch': 512,
        'replay_capacity': 8192, 'replay_ratio': 56 / (512 + 56)})
    runtime = options.get('runtime')
    report = write_package(model, adapter, output / 'package', runtime)
    review = {'mode': 'bounded_residual_replay', 'task_count': len(stream), 'learner': learner.state_stats(),
              'fixed_reads': sum(row['fixed_reads'] for row in results),
              'candidate_reads': sum(row['candidate_reads'] for row in results),
              'adapter_sha256': digest(adapter), 'package': str(output / 'package'), 'runtime_training': False}
    (output / 'review.json').write_text(json.dumps(review, indent=2) + '\n')
    return review


def train(options):
    mode = options.get('mode', 'base')
    if mode == 'base':
        return train_base(options)
    if mode == 'export':
        model, _, _, _ = load_base(options)
        if not options.get('adapter'):
            raise ValueError('export needs --adapter')
        return write_package(model, options['adapter'], options['output'], options.get('runtime'))
    if mode == 'residual':
        if not options.get('checkpoint'):
            raise ValueError('residual training needs --checkpoint')
        return train_residual(options)
    raise ValueError(f'unknown training mode: {mode}')
