import argparse
import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch


def main(args):
    head_path = args.depthforge_head or args.rein_head
    if not head_path:
        raise ValueError("Please specify --depthforge_head (or --rein_head).")

    head_weights = torch.load(head_path, map_location="cpu", weights_only=False)
    backbone_weights = torch.load(args.backbone, map_location="cpu", weights_only=False)
    if isinstance(backbone_weights, dict) and "state_dict" in backbone_weights:
        backbone_weights = backbone_weights["state_dict"]

    head_sd = (
        dict(head_weights["state_dict"])
        if isinstance(head_weights, dict) and "state_dict" in head_weights
        else dict(head_weights)
    )

    for k, v in backbone_weights.items():
        full_k = k if k.startswith("backbone.") else f"backbone.{k}"
        if "backbone.depthforge." in full_k and full_k in head_sd:
            continue
        head_sd[full_k] = v

    torch.save({"state_dict": head_sd}, args.segmentor_save_path)
    print(f"Saved combined checkpoint to {args.segmentor_save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combine converted backbone weights and trained DepthForge adapter/head weights into a standalone checkpoint."
    )
    parser.add_argument(
        "--segmentor_save_path",
        required=True,
        help="Path to save the combined segmentor checkpoint",
    )
    parser.add_argument(
        "--backbone",
        required=True,
        help="Path to the converted backbone weights (checkpoints/dinov2_converted_depth.pth)",
    )
    parser.add_argument(
        "--depthforge_head",
        default="",
        help="Path to the trained DepthForge adapter + head checkpoint",
    )
    parser.add_argument(
        "--rein_head",
        default="",
        help="Backward-compatible alias for --depthforge_head",
    )
    main(parser.parse_args())
