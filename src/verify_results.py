"""Validate published runs against the group summary. Standard library only."""
import json, math, statistics, sys
from pathlib import Path


def verify(folder):
    rows = [json.loads(line) for line in (folder/'runs.jsonl').read_text().splitlines()]
    summary = json.loads((folder/'summary.json').read_text())
    env = json.loads((folder/'environment.json').read_text())
    assert env['backend'] == 'secretflow' and len(rows) == 36 and len(summary) == 12
    keys = {(ds, eps) for ds in ('bank','credit','bank_marketing') for eps in (None,0.1,1,10)}
    assert {(r['dataset'], r['epsilon_per_call']) for r in summary} == keys
    for group in summary:
        eps = group['epsilon_per_call']
        subset = [r for r in rows if (r['dataset'],r['epsilon_per_call']) == (group['dataset'],eps)]
        assert len(subset) == 3 and {r['seed'] for r in subset} == {17,37,73}
        for r in subset:
            assert r['backend'] == 'secretflow'
            assert r['transcript_upper_bound'] == (None if eps is None else 2*env['epochs']*eps)
        for col in ('auc','ap','accuracy'):
            v = [r[col] for r in subset]
            assert all(0 <= val <= 1 for val in v)
            for suffix, fn in [('mean', statistics.mean), ('sd', statistics.stdev)]:
                assert math.isclose(fn(v), group[col+'_'+suffix], abs_tol=1e-12)
    print('OK: 36 SecretFlow runs; 12 groups; 72 summary statistics.')


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent/'results')
