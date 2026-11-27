"""Final DAIR evaluation: KITTI GT rules, common projection checks, corrected IoU."""
from mmdet3d.evaluation.metrics import KittiMetric
from mmdet3d.registry import METRICS


@METRICS.register_module()
class UnrestrictedKittiMetric(KittiMetric):
    def __init__(self, *args, **kwargs):
        kwargs['pcd_limit_range'] = [-1e9, -1e9, -1e9, 1e9, 1e9, 1e9]
        super().__init__(*args, **kwargs)


def evaluate_saved(predictions_path, annotation, classes, output):
    import mmengine
    from mmengine.logging import MMLogger
    from thesis3d.io import write_json
    from thesis3d.evaluation.rotated_iou import install
    install()
    predictions = mmengine.load(predictions_path)
    metric = UnrestrictedKittiMetric(ann_file=str(annotation), metric='bbox')
    metric.dataset_meta = {'classes':tuple(classes)}
    MMLogger.get_instance('thesis_dair_evaluation')
    results = [{'sample_idx':int(item['sample_idx']), 'pred_instances_3d':{
        key:value.to('cpu') if hasattr(value,'to') else value
        for key,value in item['pred_instances_3d'].items()}} for item in predictions]
    values = {str(k):float(v) for k,v in metric.compute_metrics(results).items()}
    write_json(output, values)
    return values
