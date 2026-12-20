# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp
import warnings

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.chdir(osp.abspath(osp.dirname(osp.dirname(__file__))))
import sys

sys.path.append(os.curdir)

from mmengine.config import Config, DictAction
from mmengine.runner import Runner
import depthforge  # noqa: F401

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="MMSeg test (and eval) a DepthForge model")
    parser.add_argument("config", help="test config file path")
    parser.add_argument("checkpoint", help="depthforge and head checkpoint file")
    parser.add_argument("--backbone", help="optional backbone checkpoint override", default="")
    parser.add_argument(
        "--work-dir",
        "--work_dir",
        dest="work_dir",
        help="directory to dump evaluation metric results",
    )
    parser.add_argument(
        "--out",
        type=str,
        help="directory to save output prediction masks for offline evaluation",
    )
    parser.add_argument("--show", action="store_true", help="show prediction results")
    parser.add_argument(
        "--show-dir",
        help="directory where painted images will be saved",
    )
    parser.add_argument(
        "--wait-time", type=float, default=2, help="the interval of show (s)"
    )
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override settings in the used config",
    )
    parser.add_argument(
        "--launcher",
        choices=["none", "pytorch", "slurm", "mpi"],
        default="none",
        help="job launcher",
    )
    parser.add_argument("--tta", action="store_true", help="Test time augmentation")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    return args


def trigger_visualization_hook(cfg, args):
    default_hooks = cfg.default_hooks
    if "visualization" in default_hooks:
        visualization_hook = default_hooks["visualization"]
        visualization_hook["interval"] = 1
        if args.show_dir:
            visualizer = cfg.visualizer
            visualizer["save_dir"] = args.show_dir
    else:
        raise RuntimeError("VisualizationHook must be included in default_hooks.")
    return cfg


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get("work_dir", None) is None:
        cfg.work_dir = osp.join(
            "./work_dirs", osp.splitext(osp.basename(args.config))[0] + "_test"
        )

    cfg.load_from = args.checkpoint
    if args.backbone:
        cfg.model.backbone.init_cfg = dict(
            type="Pretrained", checkpoint=args.backbone
        )
        custom_hooks = list(getattr(cfg, "custom_hooks", []))
        custom_hooks.append(
            dict(type="LoadBackboneHook", checkpoint_path=args.backbone)
        )
        cfg.custom_hooks = custom_hooks

    if args.show or args.show_dir:
        cfg = trigger_visualization_hook(cfg, args)

    if args.tta:
        if "tta_pipeline" not in cfg:
            raise RuntimeError(f"tta_pipeline is not defined in {args.config}")
        if "datasets" in cfg.test_dataloader.dataset:
            for sub_ds in cfg.test_dataloader.dataset.datasets:
                sub_ds.pipeline = cfg.tta_pipeline
        else:
            cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline
        cfg.tta_model.module = cfg.model
        cfg.model = cfg.tta_model

    if args.out is not None:
        cfg.test_evaluator["output_dir"] = args.out
        cfg.test_evaluator["keep_results"] = True

    runner = Runner.from_cfg(cfg)
    runner.test()


if __name__ == "__main__":
    main()
