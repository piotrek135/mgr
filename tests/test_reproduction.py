"""Small synthetic checks; never executes research training/inference/AP."""
import copy
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from thesis3d.io import repository_root, read_json
from thesis3d.configuration import load_configuration
from thesis3d.artifacts import Artifacts

ROOT=repository_root()


class ConfigurationTests(unittest.TestCase):
    def test_all_configs_are_portable(self):
        catalog=read_json(ROOT/'configs/experiments.json')
        for stage in ('training','inference'):
            for key,record in catalog[stage].items():
                cfg=load_configuration(ROOT,record['config'])
                self.assertIn('model',cfg,key)
                self.assertNotIn('/Users/',str(cfg),key)
                self.assertNotRegex(str(cfg),r'/home/[^/]+/',key)

    def test_training_protocol(self):
        store=Artifacts()
        for model in ('smoke','imvoxelnet'):
            cfg=load_configuration(ROOT,store.catalog['training'][f'dair/{model}/finetune_full/100pct/seed2026']['config'])
            self.assertEqual(cfg['train_cfg']['max_epochs'],8)
            self.assertEqual(cfg['train_dataloader']['batch_size'],2)
            self.assertEqual(cfg['param_scheduler'][0]['milestones'],[5])
            self.assertEqual(cfg['model']['backbone']['frozen_stages'],-1)
            cfg=load_configuration(ROOT,store.catalog['training'][f'spd/{model}/continued']['config'])
            self.assertTrue(cfg['resume'])
            self.assertEqual(cfg['param_scheduler'],[])
            self.assertEqual(cfg['custom_hooks'][0]['settings']['source_epoch'],3)
            self.assertEqual(cfg['custom_hooks'][0]['settings']['decay_from_epoch'],7)

    def test_resize_tuple_type_is_preserved(self):
        store=Artifacts()
        cfg=load_configuration(ROOT,store.catalog['training']['dair/imvoxelnet/finetune_full/100pct/seed2026']['config'])
        def check(value):
            if isinstance(value,dict):
                if value.get('type') in ('Resize','mmdet.Resize') and 'scale' in value:
                    self.assertIsInstance(value['scale'],tuple)
                for child in value.values():check(child)
            elif isinstance(value,(list,tuple)):
                for child in value:check(child)
        check(cfg)

    def test_spd_epoch_four_control_uses_final_split_and_earlier_weights(self):
        store = Artifacts()
        for model in ('smoke', 'imvoxelnet'):
            identifier = f'spd/{model}/initial_evaluation'
            record = store.catalog['inference'][identifier]
            cfg = load_configuration(ROOT, record['config'])
            self.assertTrue(cfg['load_from'].endswith(f'spd_adapted_v2/train/{model}/epoch_4.pth'))
            self.assertTrue(cfg['test_dataloader']['dataset']['ann_file'].endswith('spd_v2_infos_evaluation.pkl'))
            self.assertFalse(identifier.endswith('/evaluation'))  # Do not substitute the selected later weights.

    def test_default_cli_never_runs_a_model(self):
        from thesis3d.experiments.run import main
        with tempfile.TemporaryDirectory() as workspace, \
             patch.object(sys,'argv',['run','--stage','training','--id','dair/smoke/finetune_full/100pct/seed2026','--workspace',workspace]), \
             patch('thesis3d.experiments.run.run_model',side_effect=AssertionError('Model must not run')):
            main()

    def test_missing_artifact_never_computes(self):
        with tempfile.TemporaryDirectory() as directory:
            store=Artifacts(workspace=directory)
            with self.assertRaises(FileNotFoundError):store.path('missing.pkl')

    def test_reference_tables_have_verified_provenance(self):
        from thesis3d.reporting.results import Results
        Results(ROOT).verify_reference()

    def test_changed_evaluation_input_cannot_reuse_a_result(self):
        from thesis3d.evaluation.cache import saved_evaluation
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root/'input.txt', root/'result'
            source.write_text('first')
            def compute():
                output = destination/'summary.txt'
                output.write_text('complete')
                return [output]
            saved_evaluation(destination, {'source':source}, {'threshold':.1}, compute)
            source.write_text('changed')
            with self.assertRaises(ValueError):
                saved_evaluation(destination, {'source':source}, {'threshold':.1}, compute)


@unittest.skipUnless(importlib.util.find_spec('scipy'),'Research geometry dependencies are optional')
class GeometryTests(unittest.TestCase):
    def test_bottom_centre_and_coordinate_roundtrip(self):
        import numpy as np
        from thesis3d.tracking.simpletrack import to_simpletrack,from_simpletrack
        from thesis3d.tracking.coordinates import native_to_common,common_to_native,axis_error
        boxes=np.array([[12.,2.,-1.,4.5,1.8,1.6,.63],[19.,-4.,-.7,3.,1.7,1.3,-.91]])
        transformed=to_simpletrack(boxes,[.9,.8])
        np.testing.assert_allclose(transformed[:,2],boxes[:,2]+boxes[:,5]/2)
        np.testing.assert_allclose(from_simpletrack(transformed)[0],boxes)
        l2c=np.array([[0.,-1,0,.2],[0,0,-1,-.3],[1,0,0,.5],[0,0,0,1]])
        for kind in ('LiDARInstance3DBoxes','CameraInstance3DBoxes'):
            native=common_to_native(boxes,kind,l2c,np.eye(4))
            back=native_to_common(native,kind,l2c,np.eye(4))
            np.testing.assert_allclose(back[:,:6],boxes[:,:6],atol=1e-10)
            np.testing.assert_allclose(axis_error(back[:,6]-boxes[:,6]),0,atol=1e-10)

    def test_projection_conversion_preserves_source(self):
        import numpy as np
        from thesis3d.data.coordinates import level_calibration
        K=np.array([[800.,0,960],[0,820,540],[0,0,1]])
        angle=.24;R=np.array([[0,-1.,0],[-np.sin(angle),0,-np.cos(angle)],[np.cos(angle),0,-np.sin(angle)]])
        original,P,T,_=level_calibration({'cam_K':K.ravel().tolist()},{'rotation':R.tolist(),'translation':[[.2],[-.4],[.6]]})
        np.testing.assert_allclose((P@T)[:3],original,atol=1e-10)

@unittest.skipUnless(importlib.util.find_spec('mmdet3d'),'MMDetection3D is optional in analysis mode')
class OperatorTests(unittest.TestCase):
    def test_diagnostic_projection_clips_image_without_a_distance_gate(self):
        import numpy as np
        import torch
        from mmdet3d.structures import CameraInstance3DBoxes
        from thesis3d.evaluation.matching import project_predictions
        boxes = CameraInstance3DBoxes(torch.tensor([[14., 0., 15., 4., 2., 2., 0.],
                                                    [0., 0., 100., 4., 2., 2., .2]]))
        item = {'pred_instances_3d': {'bboxes_3d': boxes}}
        camera = {'cam2img': [[1000,0,960,0],[0,1000,540,0],[0,0,1,0]], 'width':1920, 'height':1080}
        rectangles, valid = project_predictions(item, {'images': {'CAM2': camera}})
        np.testing.assert_array_equal(valid, [True, True])
        self.assertEqual(rectangles[0,2], 1920)
        self.assertTrue(np.all(rectangles[:,[0,2]] >= 0) and np.all(rectangles[:,[0,2]] <= 1920))

    def test_rotated_iou_matches_corner_geometry(self):
        import numpy as np
        import torch
        from shapely.geometry import Polygon
        from mmdet3d.structures import CameraInstance3DBoxes
        from thesis3d.evaluation.rotated_iou import rotate_iou_corrected,install
        boxes=np.array([[0.,1.,20.,4.,1.5,1.8,.6],[.5,1.,20.3,3.,1.5,2.,-.8]],dtype=np.float32)
        corners=CameraInstance3DBoxes(torch.tensor(boxes)).corners.numpy()
        polygons=[Polygon(c[:,[0,2]]).convex_hull for c in corners]
        reference=np.array([[a.intersection(b).area/a.union(b).area for b in polygons] for a in polygons])
        install('cpu')
        np.testing.assert_allclose(rotate_iou_corrected(boxes[:,[0,2,3,5,6]],boxes[:,[0,2,3,5,6]]),reference,atol=2e-5)

    def test_official_simpletrack_is_causal_and_resets(self):
        import numpy as np
        import torch
        import yaml
        store=Artifacts()
        if not store.simpletrack.is_dir() or importlib.util.find_spec('filterpy') is None:
            self.skipTest('Optional SimpleTrack checkout/dependencies are unavailable')
        sys.path.insert(0,str(store.simpletrack))
        from mmdet3d.structures import LiDARInstance3DBoxes
        from thesis3d.tracking.simpletrack import process_frames
        settings=read_json(ROOT/'configs/simpletrack.json')
        configurations={}
        for name in ('Car','Pedestrian'):
            cfg=yaml.safe_load((store.simpletrack/settings['upstream_configs'][name]).read_text())
            for key,value in settings['overrides'].items():
                a,b=key.split('.');cfg[a][b]=value
            configurations[name]=cfg
        boxes=np.array([[12.,2.,-1.,4.5,1.8,1.6,.63],[19.,-4.,-.7,3.,1.7,1.3,-.91]])
        predictions=[];metadata=[]
        for i,time in enumerate([0,90000,220000,270000,410000,500000,620000,10000000]):
            n=0 if i==3 else 2
            fields={'sample_idx':i,'frame_id':str(i),'sequence_id':'a' if i<7 else 'b',
                    'camera_key':'fixed','segment_id':'a' if i<7 else 'b','timestamp_us':time}
            moved=boxes.copy();moved[:,0]+=min(time/1e6,.7)
            predictions.append({**fields,'pred_instances_3d':{'bboxes_3d':LiDARInstance3DBoxes(torch.tensor(moved[:n])),
                'scores_3d':torch.tensor([.9,.8][:n]),'labels_3d':torch.tensor([0,1][:n],dtype=torch.long)}})
            metadata.append({**fields,'lidar2cam':np.eye(4),'common_from_lidar':np.eye(4)})
        full,trace,_=process_frames(predictions,metadata,('Car','Pedestrian'),configurations,progress=False)
        prefix,_,_=process_frames(predictions[:5],metadata[:5],('Car','Pedestrian'),configurations,progress=False)
        for a,b in zip(full,prefix):
            for key in ('scores_3d','labels_3d','track_ids'):
                torch.testing.assert_close(a['pred_instances_3d'][key],b['pred_instances_3d'][key])
            torch.testing.assert_close(a['pred_instances_3d']['bboxes_3d'].tensor,b['pred_instances_3d']['bboxes_3d'].tensor)
        old={r['track_id'] for r in trace if r['sequence_id']=='a'}
        new={r['track_id'] for r in trace if r['sequence_id']=='b'}
        self.assertTrue(old and new and old.isdisjoint(new))


if __name__=='__main__':unittest.main()
