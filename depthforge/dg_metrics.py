from collections import defaultdict
import os.path as osp
from typing import Dict, Sequence

import numpy as np
from mmengine.logging import MMLogger, print_log
from mmseg.evaluation.metrics.iou_metric import IoUMetric
from mmseg.registry import METRICS
from PIL import Image


@METRICS.register_module()
class DGIoUMetric(IoUMetric):
    def __init__(self, dataset_keys=(), mean_used_keys=(), **kwargs):
        super().__init__(**kwargs)
        self.dataset_keys = list(dataset_keys)
        self.mean_used_keys = list(mean_used_keys) if mean_used_keys else list(dataset_keys)

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        num_classes = len(self.dataset_meta["classes"])
        for data_sample in data_samples:
            pred_label = data_sample["pred_sem_seg"]["data"].squeeze()
            if not self.format_only:
                label = data_sample["gt_sem_seg"]["data"].squeeze().to(pred_label)
                res1, res2, res3, res4 = self.intersect_and_union(
                    pred_label, label, num_classes, self.ignore_index
                )
                dataset_key = "unknown"
                seg_map_path = data_sample.get("seg_map_path", "")
                for key in self.dataset_keys:
                    if key in seg_map_path:
                        dataset_key = key
                        break
                self.results.append([dataset_key, res1, res2, res3, res4])
            if self.output_dir is not None:
                basename = osp.splitext(osp.basename(data_sample["img_path"]))[0]
                png_filename = osp.abspath(osp.join(self.output_dir, f"{basename}.png"))
                output_mask = pred_label.cpu().numpy()
                if data_sample.get("reduce_zero_label", False):
                    output_mask = output_mask + 1
                output = Image.fromarray(output_mask.astype(np.uint8))
                output.save(png_filename)

    def compute_metrics(self, results: list) -> Dict[str, float]:
        dataset_results = defaultdict(list)
        metrics = {}
        for result in results:
            dataset_results[result[0]].append(result[1:])
        metrics_type2mean = defaultdict(list)
        acdc_ious = []
        acdc_keys = {"night/", "fog/", "rain/", "snow/"}
        for key, key_result in dataset_results.items():
            logger: MMLogger = MMLogger.get_current_instance()
            print_log(f"----------metrics for {key}------------", logger)
            key_metrics = super().compute_metrics(key_result)
            print_log(f"number of samples for {key}: {len(key_result)}", logger)
            for k, v in key_metrics.items():
                metrics[f"{key}_{k}"] = v
                if key in self.mean_used_keys:
                    metrics_type2mean[k].append(v)
                if key in acdc_keys and k == "mIoU":
                    acdc_ious.append(v)
        if len(acdc_ious) == 4:
            metrics["acdc_mIoU"] = sum(acdc_ious) / 4.0
        for k, v in metrics_type2mean.items():
            if v:
                metrics[f"mean_{k}"] = sum(v) / len(v)
        return metrics
