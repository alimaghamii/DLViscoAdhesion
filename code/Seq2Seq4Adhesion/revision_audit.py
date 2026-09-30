"""Read-only audit of legacy CSV row handling, partitions and training histories."""
from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import train_test_split
from revision_data import ROOT,sha,write_json


def audit(output):
    files=[ROOT/f'data/processed/seq2seq/slice_{i}.csv' for i in range(1,5)]
    data=[np.loadtxt(p,delimiter=',') for p in files]
    if len({len(a) for a in data})!=1:raise ValueError('Legacy CSV row counts disagree')
    valid=~((data[0]>300).any(axis=1)|(data[1]>200).any(axis=1))
    old_valid=valid[1:];old_row_ids=np.arange(1,len(valid))[old_valid]
    tr,rem=train_test_split(np.arange(len(old_row_ids)),test_size=.2,random_state=42)
    first,second=train_test_split(rem,test_size=.5,random_state=42)
    histories=[]
    for p in sorted((ROOT/'results/training').glob('training_history_model[0-5]_*.json')):
        if p.stem.rsplit('_',1)[-1] not in ('concat','film','gated'):continue
        h=json.loads(p.read_text());history=h.get('history',h)
        epochs=len(history.get('loss',[]))
        histories.append(dict(file=str(p.relative_to(ROOT)),sha256=sha(p),epochs=epochs))
    result=dict(csv_rows=len(valid),correct_filtered_rows=int(valid.sum()),legacy_skiprows_filtered_rows=int(old_valid.sum()),
                csv_headers='No header: first line parses numerically and is a sample',
                csv_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
                training_script=dict(train=old_row_ids[tr].tolist(),validation=old_row_ids[second].tolist(),test=old_row_ids[first].tolist()),
                pareto_script=dict(train=old_row_ids[tr].tolist(),validation=old_row_ids[first].tolist(),test=old_row_ids[second].tolist()),
                training_validation_vs_pareto_test_overlap=len(second),
                interpretation='Training and pareto scripts swap validation/test labels. Saved outputs alone do not prove which branch generated each published number. Historical ranking remains exploratory; new fits use a frozen manifest.',
                histories=histories,archived_epochs=sum(h['epochs'] for h in histories),historical_search_seconds=None,
                search_allowance_hours=[108,216,324],allowance_definition='1, 2, or 3 equivalent sweeps of 18 candidates at the longest reported 6 h; not observed historical totals')
    write_json(Path(output)/'legacy_audit.json',result)
    return result
