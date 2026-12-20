import os.path as osp
from mmengine.hooks import Hook
from mmengine.runner.checkpoint import _load_checkpoint
from mmseg.registry import HOOKS


def load_backbone(checkpoint, backbone_weight_path):
    if not backbone_weight_path or not osp.isfile(backbone_weight_path):
        return
    converted_backbone_weight = _load_checkpoint(
        backbone_weight_path, map_location="cpu"
    )
    if (
        isinstance(converted_backbone_weight, dict)
        and "state_dict" in converted_backbone_weight
    ):
        converted_backbone_weight = converted_backbone_weight["state_dict"]

    target = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    for k, v in converted_backbone_weight.items():
        full_k = k if k.startswith("backbone.") else f"backbone.{k}"
        if "backbone.depthforge." in full_k and full_k in target:
            continue
        target[full_k] = v


@HOOKS.register_module()
class LoadBackboneHook(Hook):
    def __init__(self, checkpoint_path) -> None:
        self.checkpoint_path = checkpoint_path

    def after_load_checkpoint(self, runner, checkpoint: dict) -> None:
        load_backbone(checkpoint, self.checkpoint_path)
