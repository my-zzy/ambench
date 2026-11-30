"""Merge the twelve audited paired-camera datasets without changing their contents."""
from pathlib import Path
import hashlib
import json
import runpy
import pyarrow.parquet as pq

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--work-dir', required=True, type=Path)
parser.add_argument('--source-root', required=True, type=Path, help="Directory containing dataset/ with the audited collection folders.")
args = parser.parse_args()
ROOT = args.work_dir.resolve()
(ROOT / 'reports').mkdir(parents=True, exist_ok=True)
REPO = Path(__file__).resolve().parents[2]
recipe = json.loads(Path(__file__).with_name('recipe.json').read_text())
merge=runpy.run_path(str(REPO/'scripts/data/merge_openpi_datasets.py'))['merge_datasets']
reports={}
for split,episodes,dataset in [('pilot',5,recipe['pilot_dataset']),('production',100,recipe['dataset'])]:
    sources=[]
    audits=[]
    for task in recipe['tasks']:
        base=args.source_root.resolve()/task['collection_root']
        source=base/'openpi'/task['name']/split
        audit_path=base/'validation'/task['name']/split/'export_audit.json'
        audit=json.loads(audit_path.read_text())
        assert audit['status']=='passed' and audit['episodes']==episodes,str(audit_path)
        info=json.loads((source/'meta/info.json').read_text())
        assert info['total_episodes']==episodes and info['fps']==30
        assert {'ee_image','base_image'}.issubset(info['features'])
        labels=[json.loads(line) for line in (source/'meta/tasks.jsonl').read_text().splitlines()]
        assert len(labels)==1 and labels[0]['task']==task['prompt']
        sources.append(source);audits.append(str(audit_path))
    destination=ROOT/'datasets'/dataset
    merged=merge(sources,destination,episodes)
    assert merged['episodes']==episodes*12 and merged['all_terminal_pairs_retained']
    checked=0
    for row in merged['provenance']:
        source=Path(row['source']);output=destination/row['output']
        assert hashlib.sha256(source.read_bytes()).hexdigest()==row['source_sha256']
        assert hashlib.sha256(output.read_bytes()).hexdigest()==row['output_sha256']
        before,after=pq.read_table(source),pq.read_table(output)
        assert len(before)==len(after)==row['frames']
        for column in before.column_names:
            if column not in ['episode_index','index','task_index']:
                assert before[column].equals(after[column]),(row['episode_index'],column)
        assert set(after['task_index'].to_pylist())=={row['task_index']}
        checked+=1
    report={key:value for key,value in merged.items() if key!='provenance'}
    report.update(passed=True,split=split,dataset=str(destination),source_audits=audits,
        all_source_and_output_hashes_verified=True,all_non_index_columns_identical=True,
        checked_episodes=checked,recovery_episodes=0,cameras=['ee_camera','base_camera'])
    (ROOT/'reports'/f'{split}_merge_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    reports[split]=report
    print(json.dumps(report),flush=True)
(ROOT/'reports/data_preparation.json').write_text(json.dumps({'passed':True,'datasets':reports},indent=2)+'\n')
