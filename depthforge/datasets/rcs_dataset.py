import copy
import json
import os.path as osp
from typing import Any, Dict, List, Optional

import torch
from mmengine.dataset import BaseDataset
from mmengine.logging import MMLogger, print_log
from mmseg.registry import DATASETS


def _get_rcs_class_probs(data_root: str, temperature: float) -> tuple[List[int], torch.Tensor]:
    with open(osp.join(data_root, "sample_class_stats.json"), "r", encoding="utf-8") as of:
        sample_class_stats = json.load(of)
    overall_class_stats: Dict[int, int] = {}
    for s in sample_class_stats:
        for c, n in s.items():
            if c == "file":
                continue
            cid = int(c)
            overall_class_stats[cid] = overall_class_stats.get(cid, 0) + int(n)
    overall_class_stats = dict(sorted(overall_class_stats.items(), key=lambda item: item[1]))
    freq = torch.tensor(list(overall_class_stats.values()), dtype=torch.float32)
    freq = freq / torch.sum(freq)
    freq = 1.0 - freq
    probs = torch.softmax(freq / float(temperature), dim=-1)
    return list(overall_class_stats.keys()), probs


@DATASETS.register_module()
class RareClassDataset:
    """DAFormer/HRDA-style Rare-Class Sampling (RCS) wrapper for synthetic DGSS training."""

    def __init__(
        self,
        dataset: Dict[str, Any] | BaseDataset,
        pipeline: Optional[List[Dict[str, Any]]] = None,
        class_temp: float = 0.01,
        min_pixels: int = 3000,
        min_crop_pixels: int = 64,
        max_crop_retries: int = 10,
    ) -> None:
        if isinstance(dataset, dict):
            ds_cfg = copy.deepcopy(dataset)
            if pipeline is not None:
                ds_cfg["pipeline"] = pipeline
            self.dataset: BaseDataset = DATASETS.build(ds_cfg)
        else:
            self.dataset = dataset
        self.dataset.full_init()

        self.class_temp = float(class_temp)
        self.min_pixels = int(min_pixels)
        self.min_crop_pixels = int(min_crop_pixels)
        self.max_crop_retries = int(max_crop_retries)
        self.metainfo = self.dataset.metainfo

        data_root = self.dataset.data_root
        stats_path = osp.join(data_root, "sample_class_stats.json")
        swc_path = osp.join(data_root, "samples_with_class.json")
        logger = MMLogger.get_current_instance()

        self.rcs_enabled = osp.isfile(stats_path) and osp.isfile(swc_path)
        if not self.rcs_enabled:
            print_log(
                f"RCS stats not found under {data_root}; falling back to uniform sampling.",
                logger=logger,
            )
            return

        rcs_classes, rcs_probs = _get_rcs_class_probs(data_root, self.class_temp)
        with open(swc_path, "r", encoding="utf-8") as of:
            samples_with_class_and_n = json.load(of)

        basename_to_idx: Dict[str, int] = {}
        for idx in range(len(self.dataset)):
            info = self.dataset.get_data_info(idx)
            seg_path = info.get("seg_map_path", "")
            basename_to_idx[osp.basename(seg_path)] = idx

        self.samples_with_class: Dict[int, List[int]] = {}
        for c in rcs_classes:
            indices: List[int] = []
            for file_str, pixels in samples_with_class_and_n.get(str(c), []):
                if int(pixels) < self.min_pixels:
                    continue
                bname = osp.basename(file_str)
                if bname in basename_to_idx:
                    indices.append(basename_to_idx[bname])
            if indices:
                self.samples_with_class[c] = indices

        valid_mask = [c in self.samples_with_class for c in rcs_classes]
        self.rcs_classes = [c for c, ok in zip(rcs_classes, valid_mask) if ok]
        filtered_probs = torch.tensor(
            [float(p) for p, ok in zip(rcs_probs.tolist(), valid_mask) if ok],
            dtype=torch.float64,
        )
        self.rcs_classprob = filtered_probs / filtered_probs.sum()
        print_log(
            f"Initialized RareClassDataset ({len(self.dataset)} images, "
            f"{len(self.rcs_classes)} classes, T={self.class_temp}, min_pixels={self.min_pixels}).",
            logger=logger,
        )

    def full_init(self) -> None:
        self.dataset.full_init()

    def __len__(self) -> int:
        return len(self.dataset)

    def _sample_rcs_item(self) -> Any:
        cls_pos = int(torch.multinomial(self.rcs_classprob, 1).item())
        c = self.rcs_classes[cls_pos]
        candidates = self.samples_with_class[c]
        n_cand = len(candidates)
        last_sample = None
        for _ in range(self.max_crop_retries):
            pick = int(torch.randint(0, n_cand, (1,)).item())
            sample_idx = candidates[pick]
            last_sample = self.dataset.prepare_data(sample_idx)
            if self.min_crop_pixels <= 0:
                return last_sample
            data_sample = last_sample.get("data_samples")
            if data_sample is None or not hasattr(data_sample, "gt_sem_seg"):
                return last_sample
            gt = data_sample.gt_sem_seg.data
            if int((gt == c).sum().item()) >= self.min_crop_pixels:
                return last_sample
        return last_sample

    def __getitem__(self, idx: int) -> Any:
        if not self.rcs_enabled:
            return self.dataset[idx]
        return self._sample_rcs_item()
