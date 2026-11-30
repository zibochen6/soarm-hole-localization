"""Use the field-tested Orin FP32 profile with a fresh ONNX graph for the selected checkpoint."""
import hashlib,json,os,runpy,shutil
from pathlib import Path
root=Path('/trial')
selection=json.loads((root/'selection.json').read_text())
folder=root/'trt'/selection['sha256']
folder.mkdir(exist_ok=True,parents=True)
for name in ('best.pt','selection.json'):
    link=folder/name
    if not link.exists():link.symlink_to(root/name)
src=Path('/work/lowlatency/build_engine.py')
build=folder/'build/build_engine.py'
build.parent.mkdir(exist_ok=True)
shutil.copyfile(src,build)
os.environ['SOARM_TRT_PRECISION']='fp32'
runpy.run_path(str(build),run_name='__main__')
engine=build.parent/'engine/pose-fp32.engine'
link=root/'pose-fp32.engine'
tmp=link.with_suffix('.new')
tmp.unlink(missing_ok=True);tmp.symlink_to(engine.relative_to(root));tmp.replace(link)
selection['engine_sha256']=hashlib.sha256(engine.read_bytes()).hexdigest()
(root/'selection.json').write_text(json.dumps(selection,separators=(',',':')))
