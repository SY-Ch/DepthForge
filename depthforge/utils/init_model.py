# Copyright (c) OpenMMLab. All rights reserved.
import logging
import os
from pathlib import Path
from typing import Optional, Union

import torch
from mmengine import Config
from mmengine.logging import MMLogger
from mmengine.registry import init_default_scope
from mmseg.registry import MODELS
from mmseg.utils import dataset_aliases, get_classes, get_palette

from depthforge.hooks.load_backbone_hook import load_backbone

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def init_model(
    config: Union[str, Path, Config],
    checkpoint: Optional[Union[str, Path, dict]] = None,
    device: str = "cuda:0",
    cfg_options: Optional[dict] = None,
    backbone_checkpoint: Optional[str] = None,
):
    """Initialize a DepthForge segmentor from config and adapter/head checkpoint."""
    if isinstance(config, (str, Path)):
        config = Config.fromfile(str(config))
    elif not isinstance(config, Config):
        raise TypeError(
            f"config must be a filename or Config object, got {type(config)}"
        )

    if cfg_options is not None:
        config.merge_from_dict(cfg_options)
    if backbone_checkpoint:
        config.model.backbone.init_cfg = dict(
            type="Pretrained", checkpoint=backbone_checkpoint
        )

    config.model.pretrained = None
    config.model.train_cfg = None
    init_default_scope(config.get("default_scope", "mmseg"))
    MMLogger.get_instance("mmengine", log_level=logging.WARNING)

    model = MODELS.build(config.model)
    model.init_weights()

    if checkpoint is not None:
        if isinstance(checkpoint, (str, Path)):
            ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        elif isinstance(checkpoint, dict):
            head_key = "depthforge_head" if "depthforge_head" in checkpoint else "rein_head"
            ckpt = torch.load(checkpoint[head_key], map_location="cpu", weights_only=False)
            if checkpoint.get("backbone"):
                load_backbone(ckpt, checkpoint["backbone"])
        else:
            raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)}")

        state_dict = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)

        meta = ckpt.get("meta", {})
        if "dataset_meta" in meta:
            model.dataset_meta = meta["dataset_meta"]
        elif "CLASSES" in meta:
            model.dataset_meta = {
                "classes": meta["CLASSES"],
                "palette": meta["PALETTE"],
            }

    if not hasattr(model, "dataset_meta") or not model.dataset_meta:
        num_classes = model.decode_head.num_classes
        matched_name = None
        for name in dataset_aliases.keys():
            if len(get_classes(name)) == num_classes:
                matched_name = name
                break
        if matched_name is None:
            matched_name = "cityscapes"
        model.dataset_meta = {
            "classes": get_classes(matched_name),
            "palette": get_palette(matched_name),
        }

    model.cfg = config
    model.to(device)
    model.eval()
    return model
