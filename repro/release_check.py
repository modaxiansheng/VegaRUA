"""Check the dated release inventory from episode rows, without loading model weights."""
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product
import csv
import gzip
import json

ROOT = Path(__file__).resolve().parent
SUITES = ['libero_' + name for name in ('spatial', 'object', 'goal', '10')]
CORE = ['text', 'show', 'text_moved', 'show_moved']
FIVE = CORE + ['text_warn']
ALL_PRO = [s + '_' + change for s, change in product(SUITES, ('lan', 'object', 'swap', 'task'))]
FRESH = set(product(SUITES, range(10), range(50, 74)))
FRESH_TAGS = {f'{s}_t{t}_s{i}' for s, t, i in FRESH}


def records(source, seeds, conditions, suites=SUITES):
    keys = set()
    solved = Counter()
    with gzip.open(ROOT / (source + '.jsonl.gz'), 'rt', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            c = row['cell']
            key = row['suite'], row['task'], row['seed'], c
            assert key not in keys and row['solved'] in (0, 1)
            keys.add(key)
            solved[c] += int(row['solved'])
    assert keys == set(product(suites, range(10), seeds, conditions)), source
    return len(keys), solved


def experiments():
    sources = [
        ('closed/qwen', range(16, 40), FIVE, SUITES, 396, 486),
        ('closed/gemma', range(16, 40), FIVE, SUITES, 405, 408),
        ('closed/fresh', range(50, 74), FIVE, SUITES, 377, 499),
        ('closed/pro', range(5), ['text', 'show'], ALL_PRO, 329, 386),
        ('paired/original', range(50, 74), CORE, SUITES, 405, 415),
        ('replication/qwen_revised', range(50, 74), FIVE, SUITES, 446, 527),
    ]
    totals = {}
    for source, seeds, conditions, suites, text, show in sources:
        n, solved = records(source, seeds, conditions, suites)
        assert [solved['text'], solved['show']] == [text, show], source
        totals[source] = n
    assert sum(totals.values()) == 24640
    assert sum(n for k, n in totals.items() if not k.startswith('replication/')) == 19840
    return totals


def interventions():
    checked = json.loads((ROOT / 'ablation/independently_checked.json').read_bytes())
    seen = defaultdict(set)
    successes = Counter()
    with (ROOT / 'ablation/episodes.csv').open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            study, arm, tag = row['study'], row['arm'], row['tag']
            key = study, arm
            assert tag in FRESH_TAGS and tag not in seen[key]
            assert int(tag.rsplit('_s', 1)[1]) == int(row['state'])
            assert row['finish_success'] in ('0', '1')
            seen[key].add(tag)
            successes[key] += int(row['finish_success'])
    expected = {(m, method + '_' + obs)
                for m, methods in [('g', ['orig', 'full', 'guide', 'pause']), ('q', ['orig'])]
                for method in methods for obs in ('text', 'show')}
    assert set(seen) == expected
    for key, tags in seen.items():
        assert tags == FRESH_TAGS
        assert successes[key] == checked[key[0]]['success'][key[1]]
    assert checked['q']['success']['revised_text'] == 446
    assert checked['q']['success']['revised_show'] == 527
    assert not checked['q']['contrasts']['U_revised - U_orig']['holds']
    return {'ablation/' + m: sum(len(v) for k, v in seen.items() if k[0] == m) for m in ('g', 'q')}


def main():
    if not __debug__:
        raise SystemExit('Enable Python assertions to run the checks.')
    totals = experiments()
    totals.update(interventions())
    q = json.loads((ROOT / 'replication/replication.json').read_bytes())
    assert q['decision']['A'] and not q['decision']['B'] and not q['decision']['replicates']
    assert sum(totals.values()) == 34240
    for study, n in totals.items():
        print(f'{study:<30} {n:>6,}')
    print('Verified 34,240 distinct accepted episode rows across the listed runs.')
    print('Reused arms, earlier controls, repeated choices and examples are excluded from this sum.')


if __name__ == '__main__':
    main()
