#!/usr/bin/env python3
"""HW3 evaluation over the frozen June 100-user pool.

Main experiment (qwen_fixed): parse each saved Qwen response with a robust JSON
extractor (strip an outer Markdown fence / extract the first JSON object), fall
back to the RRF control only when no valid ranking can be read.
Ablation (qwen_strict): parse the SAME saved responses with a strict whole-text
`json.loads`, i.e. the HW2-style validator that rejects Markdown-fenced output.

Both use the identical candidate pool and its initial RRF order; only the
response-parsing mechanism differs, so the difference isolates the contribution
of the format-handling layer, not the model or the candidates.

Only the Python standard library is used, matching the course starter.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

TOP_K = 10
BASELINES = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def ndcg10(ranking: list[str], truth: set[str]) -> float:
    if not truth:
        return 0.0
    gain = sum(1 / __import__('math').log2(i + 2)
               for i, isin in enumerate(ranking[:10]) if isin in truth)
    ideal = sum(1 / __import__('math').log2(i + 2)
                for i in range(min(10, len(truth))))
    return gain / ideal


def robust_extract(raw: str):
    """Best-effort JSON extraction: whole text, then a Markdown fence, then the
    outermost {...} block. Returns a parsed object or None."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        pass
    match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', raw)
    candidate = match.group(1) if match else raw
    try:
        return json.loads(candidate)
    except (ValueError, TypeError):
        pass
    start, end = raw.find('{'), raw.rfind('}')
    if start != -1 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except (ValueError, TypeError):
            pass
    return None


def validate_aliases(obj, alias_to_id: dict[str, str]) -> list[str]:
    """Return a list of ISINs for a valid 10-unique-in-pool alias ranking, or
    raise ValueError with a machine-readable reason."""
    if not isinstance(obj, dict):
        raise ValueError('invalid_schema')
    if set(obj) != {'ranked_aliases'}:
        raise ValueError('invalid_schema')
    aliases = obj['ranked_aliases']
    if not isinstance(aliases, list) or len(aliases) != TOP_K:
        raise ValueError('invalid_count')
    if any(not isinstance(a, str) for a in aliases):
        raise ValueError('invalid_alias_type')
    if len(set(aliases)) != TOP_K:
        raise ValueError('duplicate_alias')
    if not set(aliases) <= set(alias_to_id):
        raise ValueError('out_of_pool_alias')
    ranked = [alias_to_id[a] for a in aliases]
    if len(set(ranked)) != TOP_K:
        raise ValueError('duplicate_isin')
    return ranked


def strict_parse(raw: str, alias_to_id):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None, 'invalid_json'
    try:
        return validate_aliases(obj, alias_to_id), None
    except ValueError as exc:
        return None, str(exc)


def robust_parse(raw: str, alias_to_id):
    obj = robust_extract(raw)
    if obj is None:
        return None, 'invalid_json'
    try:
        return validate_aliases(obj, alias_to_id), None
    except ValueError as exc:
        return None, str(exc)


def aggregate(records):
    values = [r['ndcg_at_10'] for r in records]
    nonempty = [r['ndcg_at_10'] for r in records if r['relevant_count']]
    return {
        'users': len(values),
        'nonempty_truth_users': len(nonempty),
        'empty_truth_users': len(values) - len(nonempty),
        'ndcg_at_10': sum(values) / len(values) if values else None,
        'ndcg_at_10_nonempty': sum(nonempty) / len(nonempty) if nonempty else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True,
                        help='dir with frozen_inputs.jsonl and labels.jsonl')
    parser.add_argument('--responses', type=Path, required=True,
                        help='JSONL of saved Qwen responses (raw_response per user)')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    inputs = read_jsonl(args.input_dir / 'frozen_inputs.jsonl')
    labels = {row['user_id']: set(row['relevant_ids'])
              for row in read_jsonl(args.input_dir / 'labels.jsonl')}
    if not args.responses.exists():
        raise FileNotFoundError(args.responses)
    responses = {row['user_id']: row for row in read_jsonl(args.responses)}
    missing = [row['user_id'] for row in inputs if row['user_id'] not in responses]
    if missing:
        raise ValueError(f'Missing responses for {len(missing)} users: {missing[:5]}')

    # ---- parse each saved response under both mechanisms ----
    qwen_results: dict[str, dict] = {}
    for row in inputs:
        raw = responses[row['user_id']]['raw_response']
        fixed_ids, fixed_reason = robust_parse(raw, row['alias_to_id'])
        strict_ids, strict_reason = strict_parse(raw, row['alias_to_id'])
        rrf = row['rrf_top10']
        qwen_results[row['user_id']] = {
            'raw_response': raw,
            'qwen_fixed_ids': fixed_ids if fixed_ids is not None else list(rrf),
            'qwen_fixed_reason': fixed_reason,
            'qwen_strict_ids': strict_ids if strict_ids is not None else list(rrf),
            'qwen_strict_reason': strict_reason,
            'used_rrf_fixed': fixed_ids is None,
            'used_rrf_strict': strict_ids is None,
        }

    # ---- per-user rankings and metrics ----
    per_user = []
    pool_cover_fractions, pool_cover_users = [], 0
    for row in inputs:
        uid = row['user_id']
        relevant = labels.get(uid, set())
        rankings = dict(row['baseline_rankings'])
        rankings['rrf'] = row['rrf_top10']
        rankings['qwen_strict'] = qwen_results[uid]['qwen_strict_ids']
        rankings['qwen_fixed'] = qwen_results[uid]['qwen_fixed_ids']
        # coverage: share of the user's relevant assets that are inside the pool
        pool = set(row['pool_ids'])
        in_pool = relevant & pool
        if relevant:
            pool_cover_users += 1
            pool_cover_fractions.append(len(in_pool) / len(relevant))
        for method, ranking in rankings.items():
            per_user.append({
                'user_id': uid, 'method': method,
                'relevant_count': len(relevant),
                'relevant_in_pool': len(in_pool),
                'ndcg_at_10': ndcg10(ranking, relevant),
            })

    methods = sorted({r['method'] for r in per_user})
    metrics = {m: aggregate([r for r in per_user if r['method'] == m]) for m in methods}

    # ---- failure / fallback analysis ----
    fixed_fallback = [row['user_id'] for row in inputs
                      if qwen_results[row['user_id']]['used_rrf_fixed']]
    strict_fallback = [row['user_id'] for row in inputs
                       if qwen_results[row['user_id']]['used_rrf_strict']]
    failure_analysis = {
        'qwen_fixed': {
            'accepted': len(inputs) - len(fixed_fallback),
            'rrf_fallback': len(fixed_fallback),
            'reasons': Counter(qwen_results[u]['qwen_fixed_reason']
                               for u in qwen_results),
        },
        'qwen_strict': {
            'accepted': len(inputs) - len(strict_fallback),
            'rrf_fallback': len(strict_fallback),
            'reasons': Counter(qwen_results[u]['qwen_strict_reason']
                               for u in qwen_results),
        },
        'coverage_in_pool': {
            'nonempty_truth_users': pool_cover_users,
            'mean_fraction_relevant_in_pool': (
                sum(pool_cover_fractions) / len(pool_cover_fractions)
                if pool_cover_fractions else None),
        },
    }

    # ---- write outputs ----
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'per_user.json').write_text(
        json.dumps(per_user, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.output_dir / 'metrics.json').write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.output_dir / 'failure_analysis.json').write_text(
        json.dumps(failure_analysis, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (args.output_dir / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        for row in inputs:
            uid = row['user_id']
            rankings = dict(row['baseline_rankings'])
            rankings['rrf'] = row['rrf_top10']
            rankings['qwen_strict'] = qwen_results[uid]['qwen_strict_ids']
            rankings['qwen_fixed'] = qwen_results[uid]['qwen_fixed_ids']
            for method, ranking in rankings.items():
                writer.writerows((method, uid, rank, isin)
                                 for rank, isin in enumerate(ranking, 1))
    with (args.output_dir / 'qwen_parsed.jsonl').open('w', encoding='utf-8') as stream:
        for row in inputs:
            q = qwen_results[row['user_id']]
            stream.write(json.dumps({'user_id': row['user_id'],
                                     'qwen_fixed_ids': q['qwen_fixed_ids'],
                                     'qwen_fixed_reason': q['qwen_fixed_reason'],
                                     'qwen_strict_ids': q['qwen_strict_ids'],
                                     'qwen_strict_reason': q['qwen_strict_reason']},
                                    ensure_ascii=False, sort_keys=True) + '\n')

    # ---- console summary ----
    print('HW3 evaluation (June 100-user frozen pool)')
    header = ('method', 'users', 'nonempty', 'nDCG@10 all', 'nDCG@10 nonempty')
    print('  '.join(f'{h:<18}' for h in header))
    for m in methods:
        v = metrics[m]
        print(f'  {m:<18}{v["users"]:<8}{v["nonempty_truth_users"]:<9}'
              f'{v["ndcg_at_10"]:<15.6f}{v["ndcg_at_10_nonempty"]:.6f}')
    print('Coverage (mean fraction of relevant assets in pool):',
          failure_analysis['coverage_in_pool']['mean_fraction_relevant_in_pool'])
    for mech in ('qwen_fixed', 'qwen_strict'):
        fa = failure_analysis[mech]
        print(f'{mech}: accepted={fa["accepted"]} rrf_fallback={fa["rrf_fallback"]} '
              f'reasons={dict(fa["reasons"])}')


if __name__ == '__main__':
    main()