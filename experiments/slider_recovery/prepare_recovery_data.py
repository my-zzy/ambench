"""Build and audit the one-task recovery mixture without changing source data."""
from pathlib import Path
import copy
import hashlib
import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work-dir", required=True, type=Path)
parser.add_argument("--normal-dataset", required=True, type=Path)
parser.add_argument("--recovery-root", required=True, type=Path)
args = parser.parse_args()
ROOT = args.work_dir.resolve()
REPO = Path(__file__).resolve().parents[2]
RECOVERY = args.recovery_root.resolve()
REC_ID = 'my-zzy/pushslider_recovery_30hz_v1'
MIX_ID = 'my-zzy/pushslider_recovery_mix_30hz_v1'
REC_DATA = ROOT / 'datasets' / REC_ID
MIX_DATA = ROOT / 'datasets' / MIX_ID
NORMAL_DATA = args.normal_dataset.resolve()
PROMPT = 'push the slider to the right'


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    roots = [RECOVERY / f'batch_{index:02d}/lerobot' for index in range(12)]
    subprocess.run([
        sys.executable, str(REPO / 'scripts/data/export_lerobot_to_openpi.py'),
        '--dataset_roots', *map(str, roots), '--repo_id', REC_ID,
        '--output_root', str(REC_DATA), '--target_hz', '30', '--omit_base_image',
        '--preserve_terminal', '--task_prompt', PROMPT,
    ], check=True, cwd=REPO)
    audit_file = Path(__file__).with_name('audit_recovery_export.py')
    subprocess.run([sys.executable, str(audit_file), '--dataset', str(REC_DATA), '--output', str(ROOT / 'reports/recovery_export_audit.json')], check=True)

    assert not MIX_DATA.exists(), MIX_DATA
    (MIX_DATA / 'meta').mkdir(parents=True)
    records, statistics, provenance = [], [], []
    cursor = 0
    group_counts = {}
    template = None
    for label, source, repeats, expected_episodes, expected_frames in [
        ('normal', NORMAL_DATA, 1, 100, 33900),
        ('recovery', REC_DATA, 6, 24, 5218),
    ]:
        info = json.loads((source / 'meta/info.json').read_text())
        assert info['fps'] == 30 and info['total_episodes'] == expected_episodes and info['total_frames'] == expected_frames
        assert info['ambench']['openpi_export']['preserve_terminal']
        assert read_lines(source / 'meta/tasks.jsonl') == [{'task_index': 0, 'task': PROMPT}]
        if template is None:
            template = copy.deepcopy(info)
        assert info['features'] == template['features']
        episodes = read_lines(source / 'meta/episodes.jsonl')
        stats = {row['episode_index']: row['stats'] for row in read_lines(source / 'meta/episodes_stats.jsonl')}
        group_counts[label] = {'unique_episodes': expected_episodes, 'unique_frames': expected_frames, 'repeats': repeats, 'training_frames': expected_frames * repeats}
        for repeat in range(repeats):
            for episode in episodes:
                old = episode['episode_index']
                path = source / info['data_path'].format(episode_chunk=old // info['chunks_size'], episode_index=old)
                original = pq.read_table(path)
                length = len(original)
                assert length == episode['length'] and original['frame_index'].to_pylist() == list(range(length))
                index = len(records)
                table = original
                new_stats = copy.deepcopy(stats[old])
                for key, values in {'episode_index': np.full(length, index), 'index': np.arange(cursor, cursor + length)}.items():
                    table = table.set_column(table.schema.get_field_index(key), key, pa.array(values, type=table.schema.field(key).type))
                    new_stats[key] = {name: [float(getattr(np, name)(values))] for name in ('min', 'max', 'mean', 'std')}
                    new_stats[key]['count'] = [length]
                for key in table.column_names:
                    if key not in {'episode_index', 'index'}:
                        assert table[key].equals(original[key]), (path, key)
                relative = f'data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet'
                target = MIX_DATA / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, target)
                reread = pq.read_table(target)
                assert reread.equals(table), target
                records.append({'episode_index': index, 'tasks': [PROMPT], 'length': length})
                statistics.append({'episode_index': index, 'stats': new_stats})
                provenance.append({'group': label, 'repeat': repeat, 'source_episode': old, 'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'output': relative, 'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'episode_index': index, 'frames': length})
                cursor += length
            print(f'MIXED {label} repeat {repeat + 1}/{repeats}: {len(records)} episodes, {cursor} frames', flush=True)
    assert len(records) == 244 and cursor == 65208
    template.update(total_episodes=len(records), total_frames=cursor, total_tasks=1, total_chunks=1, chunks_size=1000, splits={'train': f'0:{len(records)}'}, data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet')
    template['ambench']['openpi_export'].update(source_dataset_roots=[str(NORMAL_DATA), str(REC_DATA)], preserve_terminal=True, terminal_handling='Complete episodes preserved; recovery repeated six times for frame balancing')
    write_json(MIX_DATA / 'meta/info.json', template)
    for name, rows in {'tasks': [{'task_index': 0, 'task': PROMPT}], 'episodes': records, 'episodes_stats': statistics}.items():
        (MIX_DATA / f'meta/{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    report = {'passed': True, 'episodes': len(records), 'frames': cursor, 'unique_episodes': 124, 'groups': group_counts, 'recovery_frame_probability': 31308 / cursor, 'all_data_columns_identical_except_reindexed_episode_and_global_index': True, 'all_terminal_pairs_retained': True, 'provenance': provenance}
    write_json(MIX_DATA / 'ambench_openpi_export_report.json', report)
    write_json(ROOT / 'reports/mixture_audit.json', {k: v for k, v in report.items() if k != 'provenance'})
    print(json.dumps({k: v for k, v in report.items() if k != 'provenance'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
