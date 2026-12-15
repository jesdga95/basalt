"""Causal delayed labels with a bounded pending queue."""
import sys
sys.dont_write_bytecode = True
import heapq

from online_features import PENDING_LABEL_CAP


def delayed_with_features(view, stride=4, max_pending=PENDING_LABEL_CAP):
    if stride < 1 or max_pending < 1:
        raise ValueError('delayed-label stride and pending bound must be positive')
    pending = {}
    times = []
    count = serial = dropped = unresolved = peak = 0
    outputs = len(view.horizons)
    resolved_by_horizon = [0] * outputs
    dropped_by_horizon = [0] * outputs
    unresolved_by_horizon = [0] * outputs
    view.ram = [view.initial_ram(layer) for layer in range(view.layers)]
    for token in range(view.tokens):
        while times and times[0] <= token:
            available = heapq.heappop(times)
            for _, x, horizon, target in pending.pop(available, []):
                yield x, horizon, target
                count -= 1
        for layer in range(view.layers):
            experts, current = view.sample_ids(token, layer, stride)
            for expert in experts:
                home = int(view.before[token, layer, list(view.ids[token, layer]).index(expert)]) \
                    if expert in current else 2
                x = view.features(token, layer, [expert], home)[0]
                for horizon in range(outputs):
                    observation = view.observation(token, layer, expert, home, horizon)
                    if observation is None:
                        unresolved += 1
                        unresolved_by_horizon[horizon] += 1
                        continue
                    target, available = observation
                    item = (serial, x, horizon, target)
                    serial += 1
                    if count >= max_pending:
                        farthest = max(pending)
                        if farthest <= available:
                            dropped += 1
                            dropped_by_horizon[horizon] += 1
                            continue
                        dropped_item = pending[farthest].pop()
                        dropped += 1
                        dropped_by_horizon[dropped_item[2]] += 1
                        count -= 1
                        if not pending[farthest]:
                            del pending[farthest]
                    if available not in pending:
                        pending[available] = []
                        heapq.heappush(times, available)
                    pending[available].append(item)
                    count += 1
                    resolved_by_horizon[horizon] += 1
                    peak = max(peak, count)
            view.finish_layer(layer, token)
    for available in sorted(pending):
        for _, x, horizon, target in pending[available]:
            yield x, horizon, target
    view.delayed_stats = {'dropped_labels': dropped, 'max_pending': max_pending,
                          'peak_pending': peak, 'candidate_labels': serial,
                          'unresolved_labels': unresolved, 'resolved_labels': serial - dropped,
                          'resolved_by_horizon': resolved_by_horizon,
                          'dropped_by_horizon': dropped_by_horizon,
                          'unresolved_by_horizon': unresolved_by_horizon}
