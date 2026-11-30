"""Hardware provenance for SOARM binary training. Inference does not require PyTorch."""
from pathlib import Path
import platform


def jetson_model():
    if platform.system() != 'Linux' or platform.machine().lower() not in ('aarch64','arm64'):
        return None
    # The isolated training container mounts these two hardware identifiers read-only.
    for directory in (Path('/proc/device-tree'), Path('/sys/firmware/devicetree/base'), Path('/run/soarm-device-tree')):
        try:
            model = (directory/'model').read_bytes().rstrip(b'\0').decode(errors='replace')
            compatible = (directory/'compatible').read_bytes().lower()
        except OSError:
            continue
        if b'nvidia,tegra' in compatible or 'jetson' in model.lower():
            return model
    return None


def training_environment():
    model = jetson_model()
    if not model:
        raise RuntimeError('SOARM 模型训练仅允许在 NVIDIA Jetson 上执行')
    import torch
    cuda = torch.cuda.is_available()
    return dict(platform='Jetson', board=model, machine=platform.machine(), device='cuda:0' if cuda else 'cpu',
                gpu=torch.cuda.get_device_name(0) if cuda else None, torch=str(torch.__version__), cuda=torch.version.cuda)
