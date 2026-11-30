"""Merge existing audited normal demonstrations; preserve source data and image bytes."""
from pathlib import Path
import hashlib
import json
import runpy

import pyarrow.parquet as pq

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--work-dir', required=True, type=Path)
parser.add_argument('--slider-run', required=True, type=Path)
parser.add_argument('--other-contact-run', required=True, type=Path)
args = parser.parse_args()
ROOT = args.work_dir.resolve()
(ROOT / 'reports').mkdir(parents=True, exist_ok=True)
REPO = Path(__file__).resolve().parents[2]
BASE = args.slider_run.resolve()
OTHER = args.other_contact_run.resolve()
PROMPTS = ['press the button', 'push the slider to the right', 'pull the lever upwards']
merge = runpy.run_path(str(REPO / 'scripts/data/merge_openpi_datasets.py'))['merge_datasets']
reports = {}
for split, episodes, dataset in [('pilot', 4, 'ambench_contact3_pilot_30hz_20261123'), ('production', 100, 'ambench_contact3_30hz_v1')]:
    if split == 'pilot':
        names = ['pressbutton_pilot_30hz_20261121', 'pushslider_pilot_30hz_20261121', 'pulllever_pilot_30hz_20261121']
    else:
        names = ['pressbutton_30hz_terminal_v2', 'pushslider_30hz_terminal_v1', 'pulllever_30hz_terminal_v1']
    sources = [base / 'datasets/my-zzy' / name for base, name in zip([OTHER, BASE, OTHER], names)]
    audits = [OTHER / f'validation/PressButton/{split}/export_audit.json', BASE / f'validation/{split}/export_audit.json', OTHER / f'validation/PullLever/{split}/export_audit.json']
    for source, audit_path, prompt in zip(sources, audits, PROMPTS):
        audit = json.loads(audit_path.read_text())
        assert audit.get('status') == 'passed' or audit.get('passed'), str(audit_path)
        info = json.loads((source / 'meta/info.json').read_text())
        assert info['total_episodes'] == episodes and info['fps'] == 30
        tasks = [json.loads(line) for line in (source / 'meta/tasks.jsonl').read_text().splitlines()]
        assert len(tasks) == 1 and tasks[0]['task'] == prompt
    destination = ROOT / 'datasets/my-zzy' / dataset
    merged = merge(sources, destination, episodes)
    assert merged['episodes'] == episodes * 3 and merged['all_terminal_pairs_retained']
    checked = 0
    for row in merged['provenance']:
        source_path = Path(row['source'])
        output_path = destination / row['output']
        assert hashlib.sha256(source_path.read_bytes()).hexdigest() == row['source_sha256']
        assert hashlib.sha256(output_path.read_bytes()).hexdigest() == row['output_sha256']
        before, after = pq.read_table(source_path), pq.read_table(output_path)
        assert len(before) == len(after) == row['frames']
        for column in before.column_names:
            if column not in ['episode_index', 'index', 'task_index']:
                assert before[column].equals(after[column]), (row['episode_index'], column)
        assert set(after['task_index'].to_pylist()) == {row['task_index']}
        checked += 1
    report = {key: value for key, value in merged.items() if key != 'provenance'}
    report.update(passed=True, split=split, dataset=str(destination), source_audits=[str(p) for p in audits], all_source_and_output_hashes_verified=True, all_non_index_columns_identical=True, checked_episodes=checked, recovery_episodes=0)
    assert report['frames'] == (3276 if split == 'pilot' else 81611)
    (ROOT / 'reports' / f'{split}_merge_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    reports[split] = report
    print(json.dumps(report), flush=True)
(ROOT / 'reports/data_preparation.json').write_text(json.dumps({'passed': True, 'datasets': reports}, indent=2) + '\n')
