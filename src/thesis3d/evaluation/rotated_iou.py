"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations

import numpy as np

VERSION = 'kitti_mmcv_ccw_v1'

_DEVICE = 'auto'

def rotate_iou_corrected(boxes, qboxes, criterion=-1):
    import torch
    from mmcv.ops import box_iou_rotated

    boxes, qboxes = np.asarray(boxes), np.asarray(qboxes)
    if boxes.ndim != 2 or qboxes.ndim != 2 or boxes.shape[1] != 5 or qboxes.shape[1] != 5:
        raise ValueError('Expected [N,5] KITTI rectangles')
    if not np.isfinite(boxes).all() or not np.isfinite(qboxes).all():
        raise ValueError('Non-finite rotated rectangle')
    if len(boxes) == 0 or len(qboxes) == 0:
        return np.zeros((len(boxes), len(qboxes)), dtype=boxes.dtype)
    device = _DEVICE
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    first = torch.as_tensor(boxes, dtype=torch.float32, device=device)
    second = torch.as_tensor(qboxes, dtype=torch.float32, device=device)
    with torch.no_grad():
        iou = box_iou_rotated(first, second, mode='iou', aligned=False, clockwise=False)
        if criterion == -1:
            result = iou
        else:
            area_a = first[:, 2:3]*first[:, 3:4]
            area_b = second[:, 2]*second[:, 3]
            intersection = iou*(area_a+area_b)/(1+iou)
            result = intersection/area_a if criterion == 0 else intersection/area_b if criterion == 1 else intersection
    return result.cpu().numpy().astype(boxes.dtype, copy=False)

def install(device='auto'):
    global _DEVICE
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError(device)
    from mmdet3d.evaluation.functional.kitti_utils import eval as evaluator
    _DEVICE = device
    evaluator.rotate_iou_mmcv = rotate_iou_corrected
    evaluator.bev_box_overlap = rotate_iou_corrected
    def d3_overlap(boxes, qboxes, criterion=-1):
        intersection = rotate_iou_corrected(boxes[:, [0, 2, 3, 5, 6]], qboxes[:, [0, 2, 3, 5, 6]], 2)
        evaluator.d3_box_overlap_kernel(boxes, qboxes, intersection, criterion)
        return intersection
    evaluator.d3_box_overlap = d3_overlap
    return evaluator
