"""Build an Orin-specific TensorRT engine from the frozen pose weights; allow the original rectangular crops."""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import tensorrt as trt
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
folder = HERE / 'engine'
folder.mkdir(exist_ok=True)
source = HERE.parent / 'best.pt'
lock = json.loads((HERE.parent / 'selection.json').read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest() == lock['sha256']
weight = folder / 'pose.pt'
shutil.copyfile(source, weight)
pose = YOLO(weight, task='pose')
onnx = weight.with_suffix('.onnx')
if not onnx.exists():
    # The CPU exporter hides CUDA for its process. The builder needs an independent CUDA context.
    subprocess.run([sys.executable, '-c',
        "from ultralytics import YOLO; import sys; YOLO(sys.argv[1],task='pose').export("
        "format='onnx',device='cpu',imgsz=640,dynamic=True,simplify=False,opset=17)", str(weight)],check=True)
log = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(log)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, log)
if not parser.parse_from_file(str(onnx)):
    raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
config = builder.create_builder_config()
precision=os.environ.get('SOARM_TRT_PRECISION','fp16')
if precision=='fp16':
    config.set_flag(trt.BuilderFlag.FP16)
elif precision=='fp32':
    config.clear_flag(trt.BuilderFlag.TF32)
else:
    raise ValueError(precision)
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
config.builder_optimization_level = 2
profile = builder.create_optimization_profile()
profile.set_shape(network.get_input(0).name, (1,3,32,32), (1,3,640,384), (1,3,640,640))
config.add_optimization_profile(profile)
buf = builder.build_serialized_network(network,config)
if buf is None: raise RuntimeError('TensorRT build failed')
meta = json.dumps(dict(stride=32,task='pose',batch=1,imgsz=[640,640],names=pose.names,
                       kpt_shape=[5,3],args={'dynamic':True,'nms':False},source_sha256=lock['sha256'])).encode()
target = folder / ('pose.engine' if precision=='fp16' else 'pose-fp32.engine')
tmp = target.with_suffix('.part')
with tmp.open('wb') as out:
    out.write(struct.pack('<i',len(meta)));out.write(meta);out.write(buf)
tmp.replace(target)
print(target, target.stat().st_size, flush=True)
