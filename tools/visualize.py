# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp
import warnings

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.chdir(osp.abspath(osp.dirname(osp.dirname(__file__))))
import sys

sys.path.append(os.curdir)

import mmengine
import numpy as np
from mmengine.config import Config
from mmseg.apis import inference_model
from mmseg.utils import get_classes, get_palette
from PIL import Image
import torch
import tqdm

import depthforge  # noqa: F401
from depthforge.utils import init_model

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize DepthForge predictions on images")
    parser.add_argument("config", help="Path to the configuration file.")
    parser.add_argument(
        "checkpoint",
        help="Path to the DepthForge checkpoint file.",
    )
    parser.add_argument(
        "images", help="Directory or file path of images to be processed."
    )
    parser.add_argument(
        "--suffix",
        default=".png",
        help="File suffix to filter images in a directory (default: '.png').",
    )
    parser.add_argument(
        "--not-recursive",
        action="store_false",
        help="Disable recursive search in subfolders.",
    )
    parser.add_argument(
        "--search-key",
        default="",
        help="Keyword to filter image paths within the directory.",
    )
    parser.add_argument(
        "--backbone",
        default="",
        help="Optional path to converted backbone checkpoint override.",
    )
    parser.add_argument(
        "--save_dir",
        "--save-dir",
        dest="save_dir",
        default="work_dirs/show",
        help="Directory to save rendered visualizations.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device used for inference (default: 'cuda:0').",
    )
    return parser.parse_args()


def draw_sem_seg(sem_seg: torch.Tensor, palette):
    num_classes = len(palette)
    sem_seg = sem_seg.data.squeeze(0).cpu()
    H, W = sem_seg.shape
    ids = torch.unique(sem_seg).numpy()
    ids = ids[(ids >= 0) & (ids < num_classes)]
    result = np.zeros((H, W, 3), dtype=np.uint8)
    sem_np = sem_seg.numpy()
    for label in ids:
        result[sem_np == int(label)] = np.array(palette[int(label)], dtype=np.uint8)
    return result


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if "test_pipeline" not in cfg:
        cfg.test_pipeline = [
            dict(type="LoadImageFromFile"),
            dict(type="Resize", scale=(1024, 512), keep_ratio=True),
            dict(type="PackSegInputs"),
        ]

    model = init_model(
        cfg,
        args.checkpoint,
        device=args.device,
        backbone_checkpoint=args.backbone or None,
    )
    palette = model.dataset_meta.get("palette", get_palette("cityscapes"))

    mmengine.mkdir_or_exist(args.save_dir)
    images = []
    if osp.isfile(args.images):
        images.append(args.images)
    elif osp.isdir(args.images):
        for im in mmengine.scandir(
            args.images, suffix=args.suffix, recursive=args.not_recursive
        ):
            if args.search_key in im:
                images.append(osp.join(args.images, im))
    else:
        raise FileNotFoundError(f"Image path not found: {args.images}")

    print(f"Collected {len(images)} images")
    for im_path in tqdm.tqdm(images):
        result = inference_model(model, im_path)
        pred = draw_sem_seg(result.pred_sem_seg, palette)
        img = Image.open(im_path).convert("RGB")
        pred_img = Image.fromarray(pred).resize(
            (img.width, img.height), resample=Image.NEAREST
        )
        vis = Image.new("RGB", (img.width * 2, img.height))
        vis.paste(img, (0, 0))
        vis.paste(pred_img, (img.width, 0))
        vis.save(osp.join(args.save_dir, osp.basename(im_path)))
    print(f"Results saved in {args.save_dir}")


if __name__ == "__main__":
    main()
