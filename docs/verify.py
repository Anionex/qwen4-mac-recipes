"""Recompute the four experiment summaries from the published counts and timings."""
import csv
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
def rows(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))
def read(name):
    return json.loads((BASE / name).read_text())

def main():
    blocks = rows('wikitext2/hybrid-blocks.csv')
    assert [int(b['block']) for b in blocks] == list(range(32))
    assert all(int(b['tokens']) == 1024 for b in blocks)
    ppl = math.exp(math.fsum(float(b['sum_nll']) for b in blocks) / 32768)
    assert math.isclose(ppl, read('wikitext2/summary.json')['hybrid_ppl'])
    slots = rows('draft-diagnostics/slot-hits.csv')
    rounds = sum(int(r['scored_rounds']) for r in slots)
    assert len(slots) == 8 and rounds == 2399
    hits = [sum(int(r[f'slot_{i}_hits']) for r in slots) / rounds for i in range(1, 8)]
    tiers = rows('draft-diagnostics/vocabulary.csv')
    misses, outside = (sum(int(r[k]) for r in tiers) for k in ('missed_top16', 'outside_active_vocab'))
    assert (misses, outside) == (5883, 779)
    runs = rows('mtp-dflash2/runs.csv')
    assert [r['run'] for r in runs] == ['live', 'mtp1', 'dflash1', 'dflash2', 'mtp2']
    def decode(group):
        return sum(int(r['output_tokens']) - 1 for r in group) / sum(float(r['decode_seconds']) for r in group)
    speeds = {k: decode([r for r in runs if r['run'].startswith(k)]) for k in ('mtp', 'dflash', 'live')}
    assert [round(speeds[k],2) for k in ('mtp','dflash','live')] == [86.26,77.35,84.67]
    mem = rows('1m-memory/samples.csv')
    peak = max(int(r['worker_bytes']) + int(r['frontend_bytes']) for r in mem) / 2**30
    t = read('1m-memory/timing.json')['timings']
    assert len(mem) == 402 and sum(r['pressure'] == 'warning' for r in mem) == 2
    assert t['prompt_n'] + t['predicted_n'] == 1048576
    assert round(peak,2) == 33.07
    assert math.isclose(1000*(t['predicted_n']-1)/t['predicted_ms'],t['predicted_per_second'],rel_tol=1e-8)
    print(f'Hybrid Q4 PPL: {ppl:.4f}')
    print('Top-16 coverage:', ', '.join(f'{x:.1%}' for x in hits))
    print(f'Misses inside active vocabulary: {(misses-outside)/misses:.1%}')
    print('Decode (tok/s):', ', '.join(f'{k} {v:.2f}' for k,v in speeds.items()))
    print(f"1M: {peak:.2f} GiB, {1000*(t['predicted_n']-1)/t['predicted_ms']:.1f} tok/s")

if __name__ == '__main__':
    main()
