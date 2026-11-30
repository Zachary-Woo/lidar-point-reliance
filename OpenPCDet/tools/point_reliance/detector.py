"""Frozen detector loading and in-memory forwards (GPU box only).

Imports torch and pcdet at the top. An entry script must call
runtime.enter_tools_dir() or runtime.use_tools_path() before importing
this module. load_model writes OpenPCDet's global cfg, so a process
loads exactly one detector.
"""

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import box_utils, common_utils

from point_reliance.kitti_io import index_infos, load_pickle


def load_model(cfg_file, data_root, ckpt):
    """Build the detector of cfg_file in eval mode and load the checkpoint."""
    cfg_from_yaml_file(str(cfg_file), cfg)
    logger = common_utils.create_logger()
    dataset = KittiDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        root_path=Path(data_root),
        training=False,
        logger=logger,
    )
    model = build_network(
        model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset
    )
    model.load_params_from_file(filename=str(ckpt), logger=logger, to_cpu=True)
    model.cuda()
    model.eval()
    return dataset, model


def copy_info(info):
    """Deep-copy one KITTI info so drop_info_with_name cannot mutate the cache."""
    return copy.deepcopy(info)


def build_eval_data_dict(dataset, info, points):
    """Same eval item as KittiDataset.__getitem__, with an injected cloud.

    training is already False on `dataset`, so prepare_data does not augment
    and does not shuffle. FOV filtering still happens here, after the delete,
    because that is the original eval order.
    """
    info = copy_info(info)
    sample_idx = info["point_cloud"]["lidar_idx"]
    img_shape = info["image"]["image_shape"]
    calib = dataset.get_calib(sample_idx)
    get_item_list = dataset.dataset_cfg.get("GET_ITEM_LIST", ["points"])
    input_dict = {
        "frame_id": sample_idx,
        "calib": calib,
    }
    if "annos" in info:
        annos = common_utils.drop_info_with_name(info["annos"], name="DontCare")
        loc = annos["location"]
        dims = annos["dimensions"]
        rots = annos["rotation_y"]
        gt_names = annos["name"]
        gt_boxes_camera = np.concatenate(
            [loc, dims, rots[..., np.newaxis]], axis=1
        ).astype(np.float32)
        gt_boxes_lidar = box_utils.boxes3d_kitti_camera_to_lidar(gt_boxes_camera, calib)
        input_dict.update(
            {
                "gt_names": gt_names,
                "gt_boxes": gt_boxes_lidar,
            }
        )
        if "gt_boxes2d" in get_item_list:
            input_dict["gt_boxes2d"] = annos["bbox"]
        road_plane = dataset.get_road_plane(sample_idx)
        if road_plane is not None:
            input_dict["road_plane"] = road_plane
    if "points" in get_item_list:
        cloud = np.array(points, dtype=np.float32, copy=True)
        if dataset.dataset_cfg.FOV_POINTS_ONLY:
            pts_rect = calib.lidar_to_rect(cloud[:, 0:3])
            fov_flag = dataset.get_fov_flag(pts_rect, img_shape, calib)
            cloud = cloud[fov_flag]
        input_dict["points"] = cloud
    input_dict["calib"] = calib
    data_dict = dataset.prepare_data(data_dict=input_dict)
    data_dict["image_shape"] = img_shape
    return data_dict


def forward_cloud(dataset, model, info, points):
    """One batch-of-one eval forward (harness check only).

    Returns the OpenPCDet prediction dict for that frame.
    """
    data_dict = build_eval_data_dict(dataset, info, points)
    batch = dataset.collate_batch([data_dict])
    load_data_to_gpu(batch)
    with torch.no_grad():
        pred_dicts, _recall = model(batch)
    annos = dataset.generate_prediction_dicts(
        batch, pred_dicts, dataset.class_names, output_path=None
    )
    if len(annos) != 1:
        raise RuntimeError("expected one prediction dict, got %d" % len(annos))
    return annos[0]


@dataclass
class DetectorRuntime:
    """A loaded detector plus the lookups needed to rebuild eval batches.

    index_by_frame is the val order of dataset.kitti_infos; batch_size is
    the test.py batch that wrote the detector's result.pkl.
    """

    dataset: object
    model: object
    info_by_id: dict
    index_by_frame: dict
    batch_size: int

    def forward(self, frame_id, points):
        """Forward one edited cloud inside its original eval batch."""
        return forward_in_eval_batch(
            self.dataset,
            self.model,
            self.info_by_id,
            self.index_by_frame,
            frame_id,
            points,
            self.batch_size,
        )

    def calib(self, frame_id):
        """KITTI calibration of one frame (reads the calib file, never edits it)."""
        return self.dataset.get_calib(self.info_by_id[frame_id]["point_cloud"]["lidar_idx"])


def load_runtime(infos_pkl, cfg_file, data_root, ckpt, batch_size):
    """Load infos and one checkpoint once. training stays off.

    The dataset index map is the val order used to rebuild each eval batch.
    """
    infos = load_pickle(infos_pkl)
    info_by_id = index_infos(infos)
    dataset, model = load_model(cfg_file, data_root, ckpt)
    index_by_frame = {}
    for index, info in enumerate(dataset.kitti_infos):
        frame_id = str(info["point_cloud"]["lidar_idx"])
        if frame_id in index_by_frame:
            raise RuntimeError("duplicate dataset frame id %s" % frame_id)
        index_by_frame[frame_id] = index
    if set(index_by_frame) != set(info_by_id):
        raise RuntimeError("dataset frame ids do not match kitti_infos_val.pkl")
    return DetectorRuntime(dataset, model, info_by_id, index_by_frame, int(batch_size))


def forward_in_eval_batch(dataset, model, info_by_id, index_by_frame, frame_id, points, batch_size):
    """Forward one edited cloud inside its original eval batch.

    batch_size must be the test.py batch that wrote result.pkl (4 for
    PointPillars, 2 for PV-RCNN). Other frames in the batch are loaded from
    disk and are not edited. The returned prediction dict is only the
    target frame.
    """
    index = index_by_frame[frame_id]
    start = index - (index % batch_size)
    end = min(start + batch_size, len(dataset))
    items = []
    for cursor in range(start, end):
        if cursor == index:
            items.append(build_eval_data_dict(dataset, info_by_id[frame_id], points))
        else:
            items.append(dataset[cursor])
    batch = dataset.collate_batch(items)
    load_data_to_gpu(batch)
    with torch.no_grad():
        pred_dicts, _recall = model(batch)
    annos = dataset.generate_prediction_dicts(
        batch, pred_dicts, dataset.class_names, output_path=None
    )
    if len(annos) != len(items):
        raise RuntimeError("expected %d prediction dicts, got %d" % (len(items), len(annos)))
    return annos[index - start]


def count_deleted_in_fov(points, delete_idx, calib, image_shape):
    """How many deleted points the eval FOV filter would have kept.

    Informational only. The removal mask stays the full-cloud interior set.
    """
    if delete_idx.size == 0:
        return 0
    pts_rect = calib.lidar_to_rect(points[delete_idx, 0:3])
    fov_flag = KittiDataset.get_fov_flag(pts_rect, image_shape, calib)
    return int(np.asarray(fov_flag).sum())
