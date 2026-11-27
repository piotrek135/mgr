"""Optional preview of one chosen image and saved 3D boxes."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from thesis3d.io import portable_path

EDGES=((0,1),(0,3),(0,4),(1,2),(1,5),(2,3),(2,6),(3,7),(4,5),(4,7),(5,6),(6,7))


def show_prediction(store,identifier,index=0,score_threshold=.1,show_gt=True,show_pred=True,axis=None):
    import mmengine
    import torch
    from mmdet3d.structures import CameraInstance3DBoxes
    record=store.catalog['evaluation'][identifier]
    sample=mmengine.load(store.path(record['annotations']))['data_list'][index]
    prediction=mmengine.load(store.path(record['predictions']))[index]['pred_instances_3d']
    camera=sample['images']['CAM2']
    filename=Path(camera['img_path']).name
    path=portable_path(camera['img_path'])
    if not path.is_file():
        candidates=[store.workspace/'data/processed/dair_i_kitti_level/training/image_2'/filename,
                    store.workspace/'data/raw/dair_i/single-infrastructure-side/image'/filename]
        path=next((p for p in candidates if p.is_file()),None)
    if path is None:raise FileNotFoundError(filename)
    if axis is None:
        fig,axis=plt.subplots(figsize=(14,7))
    else:
        fig=axis.figure
    axis.imshow(plt.imread(path));axis.axis('off')
    def draw(boxes,color,projection):
        corners=boxes.corners.detach().cpu().numpy()
        values=corners@projection[:3,:3].T+projection[:3,3]
        valid=(values[:,:,2]>1e-5).all(axis=1)
        for item in values[valid]:
            xy=item[:,:2]/item[:,2,None]
            for a,b in EDGES:axis.plot(xy[[a,b],0],xy[[a,b],1],color=color,linewidth=1.)
    projection=np.asarray(camera['cam2img'],dtype=float)
    boxes=prediction['bboxes_3d'];keep=prediction['scores_3d'].detach().cpu()>=score_threshold
    if type(boxes).__name__=='LiDARInstance3DBoxes':projection=projection@np.asarray(camera['lidar2cam'])
    if show_pred:
        draw(boxes.to('cpu')[keep],'#C00000',projection)
    if show_gt:
        gt=torch.tensor([o['bbox_3d'] for o in sample['instances']],dtype=torch.float32).reshape(-1,7)
        draw(CameraInstance3DBoxes(gt),'#22A447',np.asarray(camera['cam2img']))
    axis.set_xlim(0,camera['width']);axis.set_ylim(camera['height'],0)
    axis.set_title(f'{identifier}: {filename}; czerwone — predykcje, zielone — GT')
    return fig


def zero_shot_comparison(store, index=0, score_threshold=.25, destination=None):
    """Four qualitative panels for the same chosen DAIR frame; saved predictions only."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    smoke = 'adaptation/smoke/validation/zero_shot_000pct'
    imvoxelnet = 'adaptation/imvoxelnet/validation/zero_shot_000pct'
    panels = [(smoke, False, False, 'Obraz wejściowy'),
              (smoke, True, False, 'Adnotacje referencyjne'),
              (smoke, False, True, 'SMOKE'), (imvoxelnet, False, True, 'ImVoxelNet')]
    for axis, (experiment, gt, pred, title) in zip(axes.ravel(), panels):
        show_prediction(store, experiment, index, score_threshold, gt, pred, axis)
        axis.set_title(title)
    fig.tight_layout()
    if destination is not None:
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=240, bbox_inches='tight')
    return fig
