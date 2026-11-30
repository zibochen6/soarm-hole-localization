"""Package an offline Jetson training job, including the baseline, ImageNet weights and test fixtures."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile


def package(root, dest, weights):
    project = Path('workspace/soarm-screw-inspection')
    v8 = Path('tmp/datasets/soarm-hole-v8')
    baseline = Path('tmp/datasets/soarm-presence-binary/20261126-first')
    selected = {}

    def add(name, source=None):
        selected[str(name)] = root/(source or name)

    add('train-on-jetson.sh', project/'data-collection/train-binary-jetson.sh')
    for name in ('model.json','model.onnx','dataset.zip','audit-exclude.json'):
        add(baseline/name)
    for name in ('binary_training_host','binary_dataset','binary_evaluation','binary_collection_rounds',
                 'train_binary_collection','assess_binary_collection'):
        add(project/'src'/(name+'.py'))
    for name in ('binary_trial','continuous_inspection','inspection_progress','inspection_pace','station_scene',
                 'presence_pixels','screw_view_quality','v8_presence','station_qualification','acceptance_trial',
                 'jaw_recovery','v8_live_presence','candidate_live'):
        add(v8/(name+'.py'))
    for name in ('screw_view_refs.npz','schema.json','diagnostics/continuous/empty-station.png',
                 'diagnostics/continuous/empty-8173282.jpg','diagnostics/continuous/empty-8173312.jpg',
                 'diagnostics/checklist-faces/hand-7306271.jpg','diagnostics/checklist-faces/reported-close.jpg',
                 'diagnostics/gripper-turn/frames/screen-7168355.png','diagnostics/gripper-turn/frames/screen-7168630.png',
                 'diagnostics/gripper-front/jetson-sequences.json'):
        add(v8/name)
    for pattern in ('test_*.py','jaw_references/*','diagnostics/gripper-front/*.jpg'):
        for path in sorted((root/v8).glob(pattern)):
            if path.is_file():
                add(path.relative_to(root))
    cache_name='torch-cache/hub/checkpoints/mobilenet_v3_small-047dcff4.pth'
    if not hashlib.sha256(weights.read_bytes()).hexdigest().startswith('047dcff4'):
        raise ValueError('ImageNet MobileNetV3-Small 缓存权重校验失败')
    selected[cache_name]=weights
    expected=json.loads((root/baseline/'model.json').read_text())['sha256']
    if hashlib.sha256((root/baseline/'model.onnx').read_bytes()).hexdigest()!=expected:
        raise ValueError('历史 A0 模型校验失败')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with NamedTemporaryFile(dir=dest.parent) as tmp:
        with tarfile.open(fileobj=tmp,mode='w:gz') as tar:
            sums=[]
            for name,source in sorted(selected.items()):
                tar.add(source,arcname='soarm-binary-jetson/'+name,recursive=False)
                sums.append(hashlib.sha256(source.read_bytes()).hexdigest()+'  '+name)
            data=('\n'.join(sums)+'\n').encode()
            info=tarfile.TarInfo('soarm-binary-jetson/SHA256SUMS')
            info.size=len(data)
            tar.addfile(info,io.BytesIO(data))
        tmp.flush()
        dest.hardlink_to(Path(tmp.name))
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,default=Path.home()/'.cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth')
    a=p.parse_args()
    print(package(Path(__file__).resolve().parents[3],a.out,a.weights))
