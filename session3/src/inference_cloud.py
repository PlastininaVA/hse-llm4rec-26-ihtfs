#!/usr/bin/env python3
"""Run Qwen2.5-1.5B-Instruct reranking for the frozen June 100-user pool.

Intended for a GPU runtime (Kaggle or Google Colab) where HuggingFace is
reachable. Reads `frozen_inputs.jsonl` (one record per user, each carrying the
full frozen HW2 prompt, the per-user alias map and the RRF control), generates a
greedy response for each user and writes `responses.jsonl` with the raw text.

Decoding matches HW2: greedy (do_sample=False, num_beams=1), max_new_tokens=96,
FP16. The model revision is pinned to the HW2 snapshot so the weights are the
same; only the runtime software differs, and its versions are recorded.

Usage (Colab / Kaggle notebook):
    # upload frozen_inputs.jsonl to the runtime, then
    python inference_cloud.py --input frozen_inputs.jsonl \
        --output responses.jsonl --model Qwen/Qwen2.5-1.5B-Instruct \
        --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
It saves incrementally and resumes from an existing --output file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
MAX_NEW_TOKENS = 96
CONTEXT_LIMIT = 8192


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def append_jsonl(path: Path, value: dict) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n')
        stream.flush()


def build_prompt(tokenizer, prompt: str) -> str:
    # Qwen2.5 chat template. Some tokenizers accept enable_thinking, others do
    # not; Qwen2.5 does not need it, so keep the call minimal.
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('frozen_inputs.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('responses.jsonl'))
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as tr_ver

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = args.device

    inputs = read_jsonl(args.input)
    if not inputs:
        sys.exit('No frozen inputs found; upload frozen_inputs.jsonl first.')
    done = {row['user_id'] for row in read_jsonl(args.output)}
    pending = [row for row in inputs if row['user_id'] not in done]
    print(f'inputs={len(inputs)} completed={len(done)} pending={len(pending)} '
          f'device={device} torch={torch.__version__} transformers={tr_ver}',
          flush=True)

    print('loading tokenizer/model ...', flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float16).to(device).eval()
    load_seconds = time.time() - t0
    print(f'model load {load_seconds:.1f}s', flush=True)

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False,
                      num_beams=1, pad_token_id=tokenizer.eos_token_id)
    timings = []
    for idx, row in enumerate(pending):
        uid = row['user_id']
        try:
            chat = build_prompt(tokenizer, row['prompt'])
            ids = tokenizer(chat, return_tensors='pt').to(device)
            n_in = int(ids['input_ids'].shape[1])
            if n_in + args.max_new_tokens > CONTEXT_LIMIT:
                raise ValueError('oversized_context')
            t = time.time()
            with torch.inference_mode():
                out = model.generate(**ids, **gen_kwargs)
            seconds = time.time() - t
            gen = out[0, ids['input_ids'].shape[1]:]
            raw = tokenizer.decode(gen, skip_special_tokens=True)
            record = {
                'user_id': uid, 'raw_response': raw, 'input_tokens': n_in,
                'output_tokens': int(gen.shape[0]),
                'generation_seconds': round(seconds, 3),
                'model': args.model, 'revision': args.revision,
                'device': device, 'torch_version': torch.__version__,
                'transformers_version': tr_ver,
            }
            append_jsonl(args.output, record)
            timings.append(seconds)
            print(f'{len(done)+1}/{len(inputs)} user={uid} seconds={seconds:.1f} '
                  f'tok={n_in}+{gen.shape[0]}', flush=True)
        except Exception as exc:
            # record a failed attempt (raw_response=None) so the pipeline can
            # report it; do not silently fabricate a ranking.
            append_jsonl(args.output, {
                'user_id': uid, 'raw_response': None,
                'generation_seconds': None, 'error': f'{type(exc).__name__}: {exc}',
                'model': args.model, 'revision': args.revision,
                'device': device, 'torch_version': torch.__version__,
                'transformers_version': tr_ver,
            })
            print(f'{len(done)+1}/{len(inputs)} user={uid} ERROR {exc}', flush=True)
        done.add(uid)

    meta = {
        'model': args.model, 'revision': args.revision, 'device': device,
        'torch_version': torch.__version__, 'transformers_version': tr_ver,
        'model_load_seconds': round(load_seconds, 2),
        'completed_responses': len(done), 'mean_generation_seconds': round(
            sum(timings) / len(timings), 3) if timings else None,
        'max_new_tokens': args.max_new_tokens,
    }
    (args.output.parent / 'inference_meta.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('DONE', json.dumps(meta))


if __name__ == '__main__':
    main()