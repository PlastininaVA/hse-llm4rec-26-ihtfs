#!/usr/bin/env python3
"""Independent hand-check of nDCG@10 for one real user (870E814DB274CFA95600).

Recomputes nDCG@10 from the raw ranking and truth using only the definition, and
compares it with the value produced by the evaluation pipeline. This is the
"personally verify at least one important result" requirement.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UID = '870E814DB274CFA95600'
TOP_K = 10


def ndcg10_hand(ranking, truth):
    """Binary nDCG@10 from the definition: DCG of the ranking vs IDCG of the
    best possible arrangement of the truth set (size <= 10)."""
    dcg = 0.0
    for i, isin in enumerate(ranking[:TOP_K], start=1):
        if isin in truth:
            dcg += 1.0 / math.log2(i + 1)          # gain 1 at rank i
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(TOP_K, len(truth)) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def read_first(pred, path):
    return next(json.loads(l) for l in path.open(encoding='utf-8') if json.loads(l)['user_id'] == pred)


def main() -> None:
    label = read_first(UID, ROOT / 'outputs/prep_main_a/labels.jsonl')
    parsed = read_first(UID, ROOT / 'outputs/eval_main/qwen_parsed.jsonl')
    frozen = read_first(UID, ROOT / 'outputs/prep_main_a/frozen_inputs.jsonl')
    truth = set(label['relevant_ids'])
    qwen_fixed = parsed['qwen_fixed_ids']
    rrf = frozen['rrf_top10']

    def dcg_terms(ranking, truth):
        return [(i, isin, isin in truth, 1.0 / math.log2(i + 1))
                for i, isin in enumerate(ranking[:TOP_K], 1)]

    qwen_dcg = dcg_terms(qwen_fixed, truth)
    rrf_dcg = dcg_terms(rrf, truth)

    qwen_ndcg = ndcg10_hand(qwen_fixed, truth)
    rrf_ndcg = ndcg10_hand(rrf, truth)

    # stored values from the pipeline
    per_user = json.loads((ROOT / 'outputs/eval_main/per_user.json').read_text(encoding='utf-8'))
    stored = {r['method']: r['ndcg_at_10'] for r in per_user if r['user_id'] == UID}

    report = {
        'user_id': UID,
        'relevant_ids': sorted(truth),
        'idcg_terms': [f'1/log2({i}+1)={1.0/math.log2(i+1):.6f}' for i in range(1, len(truth) + 1)],
        'qwen_fixed': {
            'ranking': qwen_fixed,
            'hit_terms': [(i, isin, round(g, 6)) for i, isin, hit, g in qwen_dcg if hit],
            'dcg_sum': round(sum(g for _, _, hit, g in qwen_dcg if hit), 6),
            'ndcg_hand': round(qwen_ndcg, 6),
            'ndcg_pipeline': round(stored['qwen_fixed'], 6),
            'match': abs(qwen_ndcg - stored['qwen_fixed']) < 1e-9,
        },
        'rrf': {
            'ranking': rrf,
            'hit_terms': [(i, isin, round(g, 6)) for i, isin, hit, g in rrf_dcg if hit],
            'dcg_sum': round(sum(g for _, _, hit, g in rrf_dcg if hit), 6),
            'ndcg_hand': round(rrf_ndcg, 6),
            'ndcg_pipeline': round(stored['rrf'], 6),
            'match': abs(rrf_ndcg - stored['rrf']) < 1e-9,
        },
    }
    out = ROOT / 'outputs/verification_ndcg.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()