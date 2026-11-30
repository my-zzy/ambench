"""Audit a completed export against the paired canonical source records."""
from pathlib import Path
import argparse, hashlib, io, json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

p=argparse.ArgumentParser()
p.add_argument('--dataset',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--prompt',required=True)
p.add_argument('--preview-dir',type=Path)
args=p.parse_args()
dataset=args.dataset.resolve()
manifest=json.loads((dataset/'ambench_openpi_export_report.json').read_text())
info=json.loads((dataset/'meta/info.json').read_text())
assert manifest['preserve_terminal'] and manifest['include_base_image']
assert info['fps']==30 and info['total_tasks']==1
CAMERAS = {'ee_image':'observation.images.ee_camera', 'base_image':'observation.images.base_camera'}
assert set(CAMERAS).issubset(info['features'])
tasks=[json.loads(line) for line in (dataset/'meta/tasks.jsonl').read_text().splitlines()]
assert tasks==[{'task_index':0,'task':args.prompt}],tasks
rows=[]; image_checks=0; frame_count=0; terminal_error=0.
low_contrast = {}

def decode(value,root):
    image=Image.open(io.BytesIO(value['bytes'])) if value.get('bytes') else Image.open(root/value['path'])
    rgb=np.asarray(image.convert('RGB'))
    assert rgb.shape==(384,384,3)
    if rgb.std() <= 5:
        digest=hashlib.sha256(rgb.tobytes()).hexdigest()
        low_contrast[digest]={'sha256':digest,'pixel_std':float(rgb.std()),'pixel_min':int(rgb.min()),'pixel_max':int(rgb.max()),'pixel_mean':float(rgb.mean())}
        if args.preview_dir:
            folder=args.preview_dir/'low_contrast'
            folder.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb).save(folder/(digest+'.png'))
    return rgb

for source in manifest['sources']:
    src=Path(source['dataset_root'])
    src_info=json.loads((src/'meta/info.json').read_text())
    assert source['raw_fps']==120 and source['stride']==4
    assert src_info['ambench']['state_keys']==['ee_pos','ee_quat','gripper_width']
    assert set(CAMERAS.values()).issubset(src_info['features'])
    render=json.loads((src.parent/'render-settings.json').read_text())
    assert render['/isaaclab/rendering/rendering_mode']=='balanced'
    assert render['/rtx-transient/dldenoiser/enabled'] is True
    tables=[pq.read_table(f,columns=['action','observation.state','episode_index','frame_index','timestamp']) for f in sorted((src/'data').rglob('*.parquet'))]
    native=pa.concat_tables(tables)
    source_images={}
    wanted={}
    for episode in source['episodes']:
        selected=episode['source_frame_indices']
        wanted[episode['source_episode_index']]={selected[0],selected[len(selected)//2],selected[-1]}
    for f in sorted((src/'data').rglob('*.parquet')):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=128,columns=['episode_index','frame_index',*CAMERAS.values()]):
            for item in batch.to_pylist():
                key=(item['episode_index'],item['frame_index'])
                if key[1] in wanted.get(key[0],set()):
                    source_images[key]={name:decode(item[column],src) for name,column in CAMERAS.items()}
    for episode in source['episodes']:
        sid=episode['source_episode_index'];oid=episode['output_episode_index']
        n=native.filter(pa.compute.equal(native['episode_index'],sid)).sort_by('frame_index')
        selected=np.asarray(episode['source_frame_indices'])
        assert len(n)==episode['native_length'] and selected[-1]==len(n)-1
        expected=list(range(0,len(n),4))
        if expected[-1]!=len(n)-1:expected.append(len(n)-1)
        assert selected.tolist()==expected and episode['terminal_retained']
        target=pq.read_table(dataset/f'data/chunk-{oid//1000:03d}/episode_{oid:06d}.parquet')
        assert len(target)==len(selected)==episode['exported_length']
        native_state=np.asarray(n['observation.state'].to_pylist(),dtype=np.float32)
        native_action=np.asarray(n['action'].to_pylist(),dtype=np.float32)
        state=np.concatenate([np.asarray(target[k].to_pylist(),dtype=np.float32).reshape(len(target),-1) for k in ['ee_pos','ee_quat','gripper_width']],axis=1)
        action=np.asarray(target['actions'].to_pylist(),dtype=np.float32)
        assert state.shape==action.shape==(len(selected),8)
        assert np.array_equal(state,native_state[selected]) and np.array_equal(action,native_action[selected])
        for vector in (native_state,native_action,state,action):
            assert np.isfinite(vector).all() and np.max(np.abs(np.linalg.norm(vector[:,3:7],axis=1)-1))<1e-3
        assert target['frame_index'].to_pylist()==list(range(len(target)))
        assert np.allclose(target['timestamp'].to_numpy(),np.arange(len(target))/30,atol=1e-6)
        assert set(target['task_index'].to_pylist())=={0}
        for index in {0,len(target)//2,len(target)-1}:
            for name in CAMERAS:
                image=decode(target[name][index].as_py(),dataset)
                assert np.array_equal(image,source_images[(sid,int(selected[index]))][name])
                image_checks+=1
                if args.preview_dir is not None and oid==0:
                    args.preview_dir.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(image).save(args.preview_dir/f'{name}_episode0_frame{index:04d}.png')
        terminal_error=max(terminal_error,float(np.max(np.abs(action[-1]-native_action[-1]))))
        frame_count+=len(target)
        rows.append({'output_episode':oid,'source':str(src),'source_episode':sid,'native_frames':len(n),'training_frames':len(target),'terminal_pair_retained':True})
assert frame_count==info['total_frames'] and len(rows)==info['total_episodes']
assert {row['output_episode'] for row in rows}==set(range(len(rows)))
report={'status':'passed','task_prompt':args.prompt,'dataset':str(dataset),'episodes':len(rows),'training_frames':frame_count,'fps':30,'all_exported_states_and_actions_match_source':True,'all_terminal_pairs_retained':True,'terminal_action_max_error':terminal_error,'paired_images_checked':image_checks,'rendering':'balanced, denoiser enabled','export_manifest_sha256':hashlib.sha256((dataset/'ambench_openpi_export_report.json').read_bytes()).hexdigest(),'episodes_detail':rows}
report['cameras']=list(CAMERAS)
report['low_contrast_images']=list(low_contrast.values())
report['status']='needs_visual_review' if low_contrast else 'passed'
report['low_contrast_note']='Images below the historical std>5 heuristic require visual review; shape, exact source/export correspondence and all state/action checks remain enforced.'
report['synchronized_camera_pairs_checked']=image_checks//2
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='episodes_detail'},indent=2))
