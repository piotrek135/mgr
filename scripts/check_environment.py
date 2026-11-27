"""Check the reference research stack and GPU operators, without dataset jobs."""
import importlib.metadata
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    if sys.platform != 'linux' or sys.version_info[:3] != (3, 10, 20):
        raise RuntimeError('Środowisko referencyjne: WSL/Linux i Python 3.10.20.')
    expected = {
        'torch': '2.7.1+cu128', 'torchvision': '0.22.1+cu128',
        'mmcv': '2.1.0', 'mmengine': '0.10.7', 'mmdet': '3.3.0',
        'mmdet3d': '1.4.0', 'numpy': '1.26.4',
    }
    print('Python:', sys.version.split()[0], 'System:', platform.platform())
    for package, version in expected.items():
        actual = importlib.metadata.version(package)
        print(f'{package}: {actual}')
        if actual != version:
            raise RuntimeError(f'{package}: oczekiwano {version}, znaleziono {actual}.')
    import torch
    from mmcv.ops import DeformConv2dPack, box_iou_rotated
    from torchvision.ops import nms
    if not torch.cuda.is_available():
        raise RuntimeError('GPU nie jest dostępne w PyTorch.')
    print('GPU:', torch.cuda.get_device_name(0), 'CC:', torch.cuda.get_device_capability(0))
    with torch.no_grad():
        boxes = torch.tensor([[0., 0., 2., 1., 0.]], device='cuda')
        torch.testing.assert_close(box_iou_rotated(boxes, boxes, clockwise=False),
                                   torch.ones((1, 1), device='cuda'))
        layer = DeformConv2dPack(3, 4, 3, padding=1).cuda()
        result = layer(torch.zeros((1, 3, 8, 8), device='cuda'))
        if result.shape != (1, 4, 8, 8) or not torch.isfinite(result).all():
            raise RuntimeError('Nieprawidłowy wynik deformowalnej konwolucji MMCV.')
        nms(torch.tensor([[0., 0., 1., 1.]], device='cuda'), torch.ones(1, device='cuda'), .5)
    from thesis3d.artifacts import Artifacts
    store = Artifacts(ROOT)
    for path, expected_commit in (
        (store.mmdet3d, 'fe25f7a51d36e3702f961e198894580d83c4387b'),
        (store.simpletrack, '05c96bb7ed98fc179856f327544612a66c839b5e'),
    ):
        command = ['git', '-c', f'safe.directory={path}', '-C', str(path), 'rev-parse', 'HEAD']
        if subprocess.check_output(command, text=True).strip() != expected_commit:
            raise RuntimeError(f'Nieprawidłowa wersja biblioteki: {path}')
    sys.path.insert(0, str(store.simpletrack))
    from mot_3d.mot import MOTModel
    if not callable(MOTModel):
        raise RuntimeError('Nie można zaimportować SimpleTrack.')
    print('OK: wersje, operatory GPU i import SimpleTrack. Nie uruchomiono badań.')


if __name__ == '__main__':
    main()
