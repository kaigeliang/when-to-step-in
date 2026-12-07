"""Exploratory task-held-out cutoffs and alternative start times on recorded delivery traces."""
from __future__ import annotations
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from common import HERE, read_json, save_json
from evaluate import bound_votes, load_votes

STATES = ('VALID', 'INVALID', 'UNKNOWN', 'DISPUTED')
POLICIES = ('trigger_direct', 'early_trigger', 'latest_direct')
RULES = ('other_task_quartile', 'fixed_half', 'argmax')
PAIRS = (('latest_direct', 'trigger_direct'), ('latest_direct', 'early_trigger'),
         ('early_trigger', 'trigger_direct'))
METRICS = ('coverage', 'valid_per_100', 'invalid_per_100', 'known_send_error')
N_BOOT = 5000
SEED = 20261202


def read_inputs():
    """Load evidence and timings separately from the scorer-blind test outcomes."""
    ledger = read_json(HERE / 'run_complete.json')['records']
    records = []
    for rid, sha in sorted(ledger.items()):
        path = HERE / 'records' / f'{rid}.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        record = read_json(path)
        for op in record['opportunities']:
            trigger = op['arms']['trigger_direct']
            latest = op['arms']['latest_direct']
            ready = record['ready_s']
            display = op['planned_display_s']
            early_finish = ready + trigger['service_s']
            assert early_finish <= trigger['finish_s'] + 1e-7
            records.append({
                'id': rid + '_' + str(op['delay_s']), 'source': record['video_id'],
                'task': record['task'], 'delay': op['delay_s'], 'ready': ready,
                'display': display, 'early_finish': early_finish,
                'original_check_start': op['check_start_s'],
                'trigger_finish': trigger['finish_s'], 'latest_finish': latest['finish_s'],
                'trigger_score': trigger['score'], 'latest_score': latest['score'],
                'trigger_argmax': trigger['choice'] == 'A', 'latest_argmax': latest['choice'] == 'A',
            })
    assert len(records) == 120 and len(set(r['id'] for r in records)) == 120
    return records


def fit(scores, tasks, video_indices, weights):
    """Fit other-task score cutoffs. Reference labels and service times are intentionally absent."""
    thresholds = np.empty((len(weights), len(scores)))
    valid_draw = np.ones(len(weights), dtype=bool)
    folds = {}
    for task in sorted(set(tasks)):
        held = tasks == task
        train_indices = np.flatnonzero(~held)
        test_indices = np.flatnonzero(held)
        train_videos = set(video_indices[train_indices])
        test_videos = set(video_indices[test_indices])
        assert len(train_videos) == 8 and len(test_videos) == 2 and train_videos.isdisjoint(test_videos)
        assert len(train_indices) == 96 and len(test_indices) == 24
        order = train_indices[np.argsort(-scores[train_indices], kind='stable')]
        multiplicities = weights[:, video_indices[order]]
        rank_sums = np.cumsum(multiplicities, axis=1)
        n_train = rank_sums[:, -1]
        kth = (n_train + 3) // 4
        boundary = np.argmax(rank_sums >= kth[:, None], axis=1)
        cut = scores[order[boundary]]
        thresholds[:, test_indices] = cut[:, None]
        train_ok = n_train > 0
        valid_draw &= train_ok | (weights[:, list(test_videos)].sum(axis=1) == 0)
        folds[task] = {
            'train_source_indices': sorted(int(x) for x in train_videos),
            'test_source_indices': sorted(int(x) for x in test_videos),
            'n_train_scores': len(order), 'kth_highest': int(kth[0]),
            'cut': float(cut[0]),
            'train_scores_above_or_equal': int((scores[order] >= cut[0]).sum()),
            'boundary_ties': int((scores[order] == cut[0]).sum()),
        }
        assert np.isclose(cut[0], np.sort(scores[order])[-24])
    return thresholds, valid_draw, folds


def safe_ratio(numer, denom):
    return np.divide(numer, denom, out=np.full_like(numer, np.nan, dtype=float), where=denom != 0)


def interval(series):
    draws = series[1:]
    good = draws[np.isfinite(draws)]
    return {'point': float(series[0]) if np.isfinite(series[0]) else None,
            'interval': list(np.quantile(good, [.025, .975])) if len(good) else None,
            'defined_draws': len(good)}


def counts_at(mask, selection, timely, labels):
    send = selection & timely & mask
    return {
        'n': int(sum(mask)), 'score_selected': int(sum(selection & mask)),
        'send': int(sum(send)), 'timeout': int(sum((~timely) & mask)),
        'selected_but_timed_out': int(sum(selection & (~timely) & mask)),
        'sent_by_reference': {label: int(sum(send & (labels == label))) for label in STATES},
    }


def main():
    rows = read_inputs()
    tasks = np.array([r['task'] for r in rows])
    sources = sorted({r['source'] for r in rows})
    vids = np.array([sources.index(r['source']) for r in rows])
    delays = np.array([r['delay'] for r in rows])
    display = np.array([r['display'] for r in rows])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(sources), (N_BOOT, len(sources)))
    weights = np.array([[1] * len(sources)] + [np.bincount(row, minlength=len(sources)).tolist() for row in draws])
    point_and_boot = weights[:, vids]
    all_rows = np.full(len(rows), True)
    keys = ['trigger', 'latest']
    score = {k: np.array([r[k + '_score'] for r in rows]) for k in keys}
    argmax = {k: np.array([r[k + '_argmax'] for r in rows]) for k in keys}
    fit_results = {k: fit(score[k], tasks, vids, weights) for k in keys}

    # Only join labels after the complete fold-specific cutoff matrices are settled.
    left = bound_votes('a', load_votes(HERE / 'votes/a'))
    right = bound_votes('b', load_votes(HERE / 'votes/b'))
    gold = np.array([left[r['id']] if left[r['id']] == right[r['id']] else 'DISPUTED' for r in rows])
    reference = Counter(gold.tolist())
    metrics = {}
    output = {}
    selected_rows = []
    for rule in RULES:
        metrics[rule] = {}
        output[rule] = {'policies': {}, 'paired_contrasts': {}}
        for arm in POLICIES:
            base = 'latest' if arm == 'latest_direct' else 'trigger'
            end = 'early_finish' if arm == 'early_trigger' else base + '_finish'
            timely = np.array([r[end] for r in rows]) <= display
            thresholds, valid_draw, fold_details = fit_results[base]
            if rule == 'other_task_quartile':
                chosen = score[base][None, :] >= thresholds
                support = valid_draw
            else:
                point_chosen = (score[base] >= .5) if rule == 'fixed_half' else argmax[base]
                chosen = np.broadcast_to(point_chosen, point_and_boot.shape)
                support = np.ones(len(weights), dtype=bool)
            send = point_and_boot * chosen * timely
            n = point_and_boot.sum(axis=1)
            state_counts = {s: (send * (gold == s)).sum(axis=1) for s in STATES}
            series = {
                'coverage': safe_ratio(send.sum(axis=1), n),
                'valid_per_100': safe_ratio(state_counts['VALID'] * 100, n),
                'invalid_per_100': safe_ratio(state_counts['INVALID'] * 100, n),
                'known_send_error': safe_ratio(state_counts['INVALID'], state_counts['VALID'] + state_counts['INVALID']),
            }
            for vector in series.values():
                vector[~support] = np.nan
            metrics[rule][arm] = series
            output[rule]['policies'][arm] = {
                'pooled_counts': counts_at(all_rows, chosen[0], timely, gold),
                'metrics': {m: interval(vector) for m, vector in series.items()},
                'by_delay': {str(d): counts_at(delays == d, chosen[0], timely, gold) for d in [4, 12]},
                'by_task': {t: counts_at(tasks == t, chosen[0], timely, gold) for t in sorted(set(tasks))},
            }
            if rule == 'other_task_quartile':
                output[rule]['policies'][arm]['fold_cutoffs'] = fold_details
            for idx, r in enumerate(rows):
                selected_rows.append({'endpoint_id': r['id'], 'source': r['source'], 'task': r['task'],
                    'delay_s': r['delay'], 'arm': arm, 'rule': rule, 'score': score[base][idx],
                    'cutoff': thresholds[0,idx] if rule == 'other_task_quartile' else .5 if rule == 'fixed_half' else '',
                    'modeled_start_s': r['ready'] if arm == 'early_trigger' else r['original_check_start'],
                    'finish_s': r[end], 'scheduled_display_s': r['display'],
                    'score_selected': int(chosen[0,idx]), 'timely': int(timely[idx]),
                    'sent': int(chosen[0,idx] and timely[idx]), 'reference': gold[idx]})
        for a, b in PAIRS:
            output[rule]['paired_contrasts'][f'{a}_minus_{b}'] = {
                m: interval(metrics[rule][a][m] - metrics[rule][b][m]) for m in METRICS
            }
    assert reference == {'VALID': 24, 'INVALID': 55, 'UNKNOWN': 15, 'DISPUTED': 26}
    assert output['argmax']['policies']['trigger_direct']['pooled_counts']['send'] == 115
    assert output['argmax']['policies']['latest_direct']['pooled_counts']['send'] == 113
    with (HERE / 'coverage_control_rows.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=selected_rows[0])
        writer.writeheader(); writer.writerows(selected_rows)
    save_json(HERE / 'coverage_control.json', {'protocol': 'coverage_control_protocol.json',
        'paired_candidate_opportunities': 120, 'sources': sources, 'reference': dict(reference),
        'bootstrap_refits': N_BOOT, 'seed': SEED, 'results': output})


if __name__ == '__main__':
    main()
