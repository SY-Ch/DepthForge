from argparse import ArgumentParser
import os
import os.path as osp
import sys

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.chdir(osp.abspath(osp.dirname(osp.dirname(__file__))))
sys.path.append(os.curdir)

import cv2
from mmengine.config import Config
from mmengine.model.utils import revert_sync_batchnorm
from mmseg.apis import inference_model
from mmseg.utils import get_palette
import numpy as np
import torch
import tqdm

import depthforge  # noqa: F401
from depthforge.utils import init_model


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
    parser = ArgumentParser(description="Run DepthForge semantic segmentation on a video")
    parser.add_argument("video", help="Video file path or webcam index")
    parser.add_argument("config", help="Config file")
    parser.add_argument("checkpoint", help="DepthForge checkpoint file")
    parser.add_argument(
        "--backbone",
        default="",
        help="Optional converted backbone checkpoint override",
    )
    parser.add_argument("--device", default="cuda:0", help="Device used for inference")
    parser.add_argument(
        "--palette",
        default="cityscapes",
        help="Color palette used for segmentation map",
    )
    parser.add_argument(
        "--show", action="store_true", help="Whether to display result window"
    )
    parser.add_argument(
        "--show-wait-time", default=1, type=int, help="Wait time after imshow (ms)"
    )
    parser.add_argument(
        "--output-file", default=None, type=str, help="Output blended video file path"
    )
    parser.add_argument(
        "--output-fourcc", default="mp4v", type=str, help="Fourcc of the output video"
    )
    parser.add_argument(
        "--output-fps", default=-1, type=int, help="FPS of the output video"
    )
    parser.add_argument(
        "--output-height", default=-1, type=int, help="Frame height of the output video"
    )
    parser.add_argument(
        "--output-width", default=-1, type=int, help="Frame width of the output video"
    )
    parser.add_argument(
        "--opacity",
        type=float,
        default=0.5,
        help="Opacity of painted segmentation map in (0, 1].",
    )
    args = parser.parse_args()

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
    if args.device == "cpu":
        model = revert_sync_batchnorm(model)
    palette = get_palette(args.palette)

    video_source = int(args.video) if str(args.video).isdigit() else args.video
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.video}")

    input_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    input_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    input_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    input_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if args.output_file:
        fusion_file = args.output_file
        base, ext = osp.splitext(args.output_file)
        segmap_file = f"{base}_segmap{ext or '.mp4'}"
    elif isinstance(video_source, str):
        base, ext = osp.splitext(video_source)
        fusion_file = f"{base}_fusion{ext or '.mp4'}"
        segmap_file = f"{base}_segmap{ext or '.mp4'}"
    else:
        fusion_file = "webcam_fusion.mp4"
        segmap_file = "webcam_segmap.mp4"

    fourcc = cv2.VideoWriter_fourcc(*args.output_fourcc)
    output_fps = args.output_fps if args.output_fps > 0 else input_fps
    output_height = args.output_height if args.output_height > 0 else int(input_height)
    output_width = args.output_width if args.output_width > 0 else int(input_width)

    writer_fusion = cv2.VideoWriter(
        fusion_file, fourcc, output_fps, (output_width, output_height), True
    )
    writer_segmap = cv2.VideoWriter(
        segmap_file, fourcc, output_fps, (output_width, output_height), True
    )

    bar = tqdm.tqdm(total=input_length if input_length > 0 else None)
    try:
        while True:
            flag, frame = cap.read()
            if not flag:
                break
            bar.update(1)
            result = inference_model(model, frame)
            pred = draw_sem_seg(result.pred_sem_seg, palette)
            pred_bgr = pred[:, :, ::-1]
            draw_img = (
                pred_bgr * args.opacity + frame * (1.0 - args.opacity)
            ).astype(np.uint8)

            if args.show:
                cv2.imshow("video_demo", draw_img)
                cv2.waitKey(args.show_wait_time)
            if (
                draw_img.shape[0] != output_height
                or draw_img.shape[1] != output_width
            ):
                draw_img = cv2.resize(draw_img, (output_width, output_height))
                pred_bgr = cv2.resize(
                    pred_bgr, (output_width, output_height), interpolation=cv2.INTER_NEAREST
                )
            writer_fusion.write(draw_img)
            writer_segmap.write(pred_bgr.astype(np.uint8))
    finally:
        bar.close()
        writer_fusion.release()
        writer_segmap.release()
        cap.release()


if __name__ == "__main__":
    main()
