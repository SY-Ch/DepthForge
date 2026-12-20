import os.path as osp
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model.weight_init import PretrainedInit, initialize
from mmseg.models.builder import BACKBONES, MODELS

from .depthforge import DepthForge
from .dino_v2 import DinoVisionTransformer
from .third_party.depth_anything_v2.dpt import DepthAnythingV2
from .utils import set_requires_grad, set_train


def forward_features_extra(self, x, masks=None):
    if isinstance(x, list):
        return self.forward_features_list(x, masks)
    x = self.prepare_tokens_with_masks(x, masks)
    out = []
    for blk in self.blocks:
        x = blk(x)
        out.append(x)
    return out


def _adapt_vit_state_dict(sd: dict, target_module: nn.Module) -> dict:
    """Adapt patch_embed and pos_embed shapes if checkpoint resolution/patch_size differs."""
    adapted = dict(sd)
    target_sd = dict(target_module.named_parameters())

    pe_key = "patch_embed.proj.weight"
    if pe_key in adapted and pe_key in target_sd:
        if adapted[pe_key].shape != target_sd[pe_key].shape:
            kh, kw = target_sd[pe_key].shape[-2:]
            adapted[pe_key] = F.interpolate(
                adapted[pe_key].float(),
                size=(kh, kw),
                mode="bicubic",
                align_corners=False,
            ).to(adapted[pe_key].dtype)

    pos_key = "pos_embed"
    if pos_key in adapted and pos_key in target_sd:
        if adapted[pos_key].shape != target_sd[pos_key].shape:
            src_pos = adapted[pos_key].float()
            pos_cls, pos_tokens = src_pos[:, :1, :], src_pos[:, 1:, :]
            embed_dim = pos_tokens.shape[-1]
            orig_size = int(round(pos_tokens.shape[1] ** 0.5))
            dst_tokens = target_sd[pos_key].shape[1] - 1
            dst_size = int(round(dst_tokens ** 0.5))
            if orig_size * orig_size == pos_tokens.shape[1] and dst_size * dst_size == dst_tokens:
                resized = F.interpolate(
                    pos_tokens.reshape(1, orig_size, orig_size, embed_dim).permute(0, 3, 1, 2),
                    size=(dst_size, dst_size),
                    mode="bicubic",
                    align_corners=False,
                )
                resized = resized.permute(0, 2, 3, 1).reshape(1, dst_tokens, embed_dim)
                adapted[pos_key] = torch.cat((pos_cls, resized), dim=1).to(
                    adapted[pos_key].dtype
                )
    return adapted


@BACKBONES.register_module()
class DepthForgeDinoVisionTransformer(DinoVisionTransformer):
    def __init__(
        self,
        depthforge_config=None,
        depth_encoder: str = "vitl",
        depth_checkpoint: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.depthforge: DepthForge = MODELS.build(depthforge_config)
        self.depth_checkpoint = depth_checkpoint

        model_configs = {
            "vits": {
                "encoder": "vits",
                "features": 64,
                "out_channels": [48, 96, 192, 384],
            },
            "vitb": {
                "encoder": "vitb",
                "features": 128,
                "out_channels": [96, 192, 384, 768],
            },
            "vitl": {
                "encoder": "vitl",
                "features": 256,
                "out_channels": [256, 512, 1024, 1024],
            },
            "vitg": {
                "encoder": "vitg",
                "features": 384,
                "out_channels": [1536, 1536, 1536, 1536],
            },
        }

        img_h = (
            self.patch_embed.img_size[0]
            if isinstance(self.patch_embed.img_size, tuple)
            else int(self.patch_embed.img_size)
        )
        patch_s = (
            self.patch_size[0]
            if isinstance(self.patch_size, tuple)
            else int(self.patch_size)
        )

        self.depth_anything = DepthAnythingV2(
            **model_configs[depth_encoder],
            img_size=img_h,
            patch_size=patch_s,
        )
        self.depth_anything.eval()
        self.depth_anything.pretrained.forward_features_extra = types.MethodType(
            forward_features_extra, self.depth_anything.pretrained
        )

        # Load frozen DINOv2 & Depth-Anything-V2 weights immediately so evaluation
        # (where MMEngine skips init_weights() when load_from is set) works even without --backbone.
        self.init_weights()
        set_requires_grad(self, ["depthforge"])
        set_train(self, ["depthforge"])
        self.depth_anything.eval()
        self.depth_anything.requires_grad_(False)

    def init_weights(self) -> None:
        if getattr(self, "_is_init_done", False):
            return

        ckpt_path = None
        if isinstance(self.init_cfg, dict) and self.init_cfg.get("type") in (
            "Pretrained",
            PretrainedInit,
        ):
            ckpt_path = self.init_cfg.get("checkpoint")

        if ckpt_path and not osp.isfile(ckpt_path):
            for fallback in (
                "checkpoints/dinov2_converted_depth.pth",
                "checkpoints/dinov2_vit16_512x512.pth",
            ):
                if osp.isfile(fallback):
                    ckpt_path = fallback
                    break

        has_embedded_depth = False
        if ckpt_path and osp.isfile(ckpt_path):
            raw_sd = torch.load(ckpt_path, map_location="cpu")
            if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
                raw_sd = raw_sd["state_dict"]

            dino_sd = {}
            depth_sd = {}
            for k, v in raw_sd.items():
                clean_k = k[len("backbone.") :] if k.startswith("backbone.") else k
                if clean_k.startswith("depth_anything."):
                    depth_sd[clean_k[len("depth_anything.") :]] = v
                elif not clean_k.startswith("depthforge."):
                    dino_sd[clean_k] = v

            dino_sd = _adapt_vit_state_dict(dino_sd, self)
            self.load_state_dict(dino_sd, strict=False)

            if depth_sd:
                pretrained_prefix = "pretrained."
                da_pre = {
                    k[len(pretrained_prefix) :]: v
                    for k, v in depth_sd.items()
                    if k.startswith(pretrained_prefix)
                }
                da_other = {
                    k: v
                    for k, v in depth_sd.items()
                    if not k.startswith(pretrained_prefix)
                }
                da_pre = _adapt_vit_state_dict(da_pre, self.depth_anything.pretrained)
                merged_depth_sd = {
                    **{f"pretrained.{k}": v for k, v in da_pre.items()},
                    **da_other,
                }
                self.depth_anything.load_state_dict(merged_depth_sd, strict=False)
                has_embedded_depth = True
        elif self.init_cfg:
            initialize(self, self.init_cfg)

        depth_ckpt = self.depth_checkpoint
        if not has_embedded_depth:
            if not depth_ckpt or not osp.isfile(depth_ckpt):
                if osp.isfile("checkpoints/depthanything_vit16_512x512.pth"):
                    depth_ckpt = "checkpoints/depthanything_vit16_512x512.pth"
            if depth_ckpt and osp.isfile(depth_ckpt):
                d_sd = torch.load(depth_ckpt, map_location="cpu")
                if isinstance(d_sd, dict) and "state_dict" in d_sd:
                    d_sd = d_sd["state_dict"]
                pretrained_prefix = "pretrained."
                da_pre = {
                    k[len(pretrained_prefix) :]: v
                    for k, v in d_sd.items()
                    if k.startswith(pretrained_prefix)
                }
                da_other = {
                    k: v
                    for k, v in d_sd.items()
                    if not k.startswith(pretrained_prefix)
                }
                if da_pre:
                    da_pre = _adapt_vit_state_dict(da_pre, self.depth_anything.pretrained)
                    d_sd = {
                        **{f"pretrained.{k}": v for k, v in da_pre.items()},
                        **da_other,
                    }
                self.depth_anything.load_state_dict(d_sd, strict=False)

        set_requires_grad(self, ["depthforge"])
        set_train(self, ["depthforge"])
        self.depth_anything.eval()
        self.depth_anything.requires_grad_(False)
        self._is_init_done = True

    def forward_features(self, x, masks=None):
        B, _, h, w = x.shape

        self.depth_anything.eval()
        with torch.no_grad(), torch.autocast(
            "cuda", torch.bfloat16, enabled=x.is_cuda
        ):
            depth_features = [
                feat.float()
                for feat in self.depth_anything.pretrained.forward_features_extra(x)
            ]

        H, W = h // self.patch_size, w // self.patch_size
        x = self.prepare_tokens_with_masks(x, masks)
        infer_bf16 = (not self.training) and x.is_cuda

        outs = []
        for idx, blk in enumerate(self.blocks):
            with torch.autocast("cuda", torch.bfloat16, enabled=infer_bf16):
                x = blk(x)
            if infer_bf16:
                x = x.float()
            x = self.depthforge.forward(
                x,
                depth_features[idx],
                idx,
                batch_first=True,
                has_cls_token=True,
            )
            if idx in self.out_indices:
                outs.append(
                    x[:, 1:, :].permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
                )
        return self.depthforge.return_auto(outs)

    def train(self, mode: bool = True):
        if not mode:
            return super().train(mode)
        set_requires_grad(self, ["depthforge"])
        set_train(self, ["depthforge"])
        self.depth_anything.eval()
        self.depth_anything.requires_grad_(False)
        return self

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        keys = [k for k in list(state.keys()) if "depthforge" not in k]
        for key in keys:
            state.pop(key, None)
        if args and isinstance(args[0], dict):
            for key in keys:
                args[0].pop(key, None)
        elif "destination" in kwargs and isinstance(kwargs["destination"], dict):
            for key in keys:
                kwargs["destination"].pop(key, None)
        return state
