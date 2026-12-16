#!/usr/bin/env python3
"""Bounded current-request features joined to scalar router-input projections; no future tokens."""
import sys
sys.dont_write_bytecode = True
import hashlib
from pathlib import Path

import numpy as np

import router_scores

PROMPT_DIM = 16
USER_DIM = 16
TAIL_DIM = 8
CURRENT_DIM = 8
SCALAR_DIM = 8
FEATURE_DIM = PROMPT_DIM + USER_DIM + TAIL_DIM + CURRENT_DIM + SCALAR_DIM


def mix64(values):
    values = np.asarray(values, dtype=np.uint64).copy()
    values ^= values >> np.uint64(30)
    values *= np.uint64(0xbf58476d1ce4e5b9)
    values ^= values >> np.uint64(27)
    values *= np.uint64(0x94d049bb133111eb)
    return values ^ (values >> np.uint64(31))


def hash_ids(ids, dimensions, salt):
    if dimensions < 1 or dimensions > 64:
        raise ValueError('hash feature width must be in 1..64')
    values = np.asarray(ids, dtype=np.int64)
    if np.any(values < 0):
        raise ValueError('token IDs must be nonnegative')
    if not len(values):
        return np.zeros(dimensions, dtype=np.float32)
    hashed = mix64(values.astype(np.uint64) + np.uint64(salt))
    indices = (hashed % np.uint64(dimensions)).astype(np.int64)
    signs = ((hashed & np.uint64(1)).astype(np.float32) * 2 - 1).astype(np.float64)
    result = np.bincount(indices, weights=signs, minlength=dimensions) / np.sqrt(len(values))
    return result.astype(np.float32)


def feature_names():
    return ([f'prompt_hash_{i}' for i in range(PROMPT_DIM)] + [f'current_user_hash_{i}' for i in range(USER_DIM)] +
            [f'prompt_tail_hash_{i}' for i in range(TAIL_DIM)] + [f'current_input_hash_{i}' for i in range(CURRENT_DIM)] +
            ['log_prompt_tokens', 'log_turn_index', 'first_turn', 'current_input_special', 'first_decode_input',
             'bounded_position_fraction', 'current_input_matches_prompt_end', 'bias'])


def token_features(prompt_ids, user_ids, turn_index, position, current_id, special_ids):
    prompt = list(map(int, prompt_ids))
    if not prompt or not 0 <= position < len(prompt) + 10000000:
        raise ValueError('invalid prompt or position')
    end_ids = set(prompt[-2:])
    special = int(current_id in special_ids or current_id in end_ids)
    static = np.concatenate((hash_ids(prompt, PROMPT_DIM, 0x50524f4d5054),
                             hash_ids(user_ids, USER_DIM, 0x55534552),
                             hash_ids(prompt[-8:], TAIL_DIM, 0x5441494c))).astype(np.float32)
    dynamic = np.concatenate((hash_ids([current_id], CURRENT_DIM, 0x43555252454e54),
                              np.asarray([np.log1p(len(prompt)) / 12, np.log1p(turn_index) / 3, turn_index == 0,
                                          special, position == len(prompt) - 1,
                                          min(position / max(len(prompt), 1), 8) / 8,
                                          current_id in end_ids, 1], dtype=np.float32)))
    return static, dynamic.astype(np.float32)


def causal_inputs(prompt, output, positions):
    inputs = prompt + output[:-1]
    if not len(positions) or positions[0] != len(prompt) - 1 or np.any(np.diff(positions) != 1) or \
            len(inputs) != int(positions[-1]) + 1:
        raise ValueError('causal input alignment mismatch')
    return inputs


def output_ids(record):
    log = Path(record['log'])
    stdout = log.with_suffix('.stdout.log')
    if stdout.exists():
        log = stdout
    return [int(line.split()[1]) for line in log.read_text().splitlines() if line.startswith('T ')]


def causal_context(record, tokenizer):
    sequence, raw, bias, projection = router_scores.dense_context(record)
    parsed = router_scores.read_scores(record['router_trace'])
    positions = sequence.get('position')
    if positions is None:
        positions = parsed['records']['position'].reshape(len(sequence['tokens']), sequence['layers'])[:, 0]
    turns = record['turns']
    users = record['users']
    generated = output_ids(record)
    generated_at = 0
    reset_at = np.flatnonzero(sequence['reset_before']).tolist() + [len(positions)]
    if len(turns) != len(users) or len(reset_at) != len(turns) + 1:
        raise ValueError('turn/reset geometry mismatch')
    special_ids = {i for i, kind in enumerate(tokenizer.token_types or []) if kind not in (1, 6)}
    features = np.zeros((len(positions), FEATURE_DIM), dtype=np.float32)
    turn_rows = []
    for turn_index, turn in enumerate(turns):
        prompt = [int(value) for value in Path(turn['prompt']).read_text().replace(',', ' ').split()]
        if len(prompt) != turn['prompt_tokens'] or not prompt:
            raise ValueError('saved prompt length mismatch')
        output = generated[generated_at:generated_at + turn['generated_tokens']]
        generated_at += turn['generated_tokens']
        if len(output) != turn['generated_tokens']:
            raise ValueError('saved generated-token count mismatch')
        current_user = tokenizer.encode(users[turn_index], parse_special=True)
        begin, end = reset_at[turn_index:turn_index + 2]
        absolute = positions[begin:end]
        inputs = causal_inputs(prompt, output, absolute)
        for row, position in enumerate(absolute, begin):
            static, dynamic = token_features(prompt, current_user, turn_index, int(position), inputs[position], special_ids)
            features[row] = np.concatenate((static, dynamic))
        source_begin, source_end = int(sequence['source_rows'][begin]), int(sequence['source_rows'][end - 1]) + 1
        previous_end = turn_rows[-1]['source_end'] if turn_rows else 0
        turn_rows.append({'turn': turn_index + 1, 'begin': begin, 'end': end,
                          'source_begin': source_begin, 'source_end': source_end,
                          'forced_prompt_rows': source_begin - previous_end, 'prompt_tokens': len(prompt),
                          'first_input_id': inputs[int(absolute[0])], 'expected_last_prompt_id': prompt[-1],
                          'first_input_is_last_prompt': inputs[int(absolute[0])] == prompt[-1],
                          'prompt_sha256': hashlib.sha256(','.join(map(str, prompt)).encode()).hexdigest()})
    if generated_at != len(generated):
        raise ValueError('unassigned generated tokens')
    metadata = {'feature_dimensions': FEATURE_DIM, 'projection_dimensions': projection.shape[-1],
                'feature_names': feature_names(), 'hash': 'splitmix64 signed token buckets',
                'causality': 'forced prompt-suffix rows are excluded; first generated input is the last prompt token, then already emitted tokens; full current prompt is known',
                'turns': turn_rows}
    return sequence, raw, bias, projection, features, metadata
