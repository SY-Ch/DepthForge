from typing import Sequence

import torch
import torch.nn as nn
from mmengine.hooks import Hook
from mmseg.registry import HOOKS


@HOOKS.register_module()
class SubmoduleEMAHook(Hook):
    """Lightweight EMA tracking only trainable submodules (backbone.depthforge & decode_head)."""

    priority = "ABOVE_NORMAL"

    def __init__(
        self,
        modules: Sequence[str] = ("backbone.depthforge", "decode_head"),
        momentum: float = 0.0005,
        begin_iter: int = 0,
    ) -> None:
        self.module_names = tuple(modules)
        self.momentum = float(momentum)
        self.begin_iter = int(begin_iter)
        self._modules = ()
        self._param_keys = set()
        self._shadow = {}
        self._updates = 0
        self._restored = False

    def _unwrap(self, runner) -> nn.Module:
        m = runner.model
        while hasattr(m, "module") and isinstance(m.module, nn.Module):
            m = m.module
        return m

    def _current_state(self):
        out = {}
        for name, mod in self._modules:
            for k, v in mod.state_dict().items():
                out[f"{name}.{k}"] = v
        return out

    def before_run(self, runner) -> None:
        src = self._unwrap(runner)
        self._modules = tuple((n, src.get_submodule(n)) for n in self.module_names)
        self._param_keys = {
            f"{n}.{pk}" for n, mod in self._modules for pk, _ in mod.named_parameters()
        }
        self._shadow = {k: v.detach().clone() for k, v in self._current_state().items()}

    def before_train(self, runner) -> None:
        if not self._restored:
            self._shadow = {
                k: v.detach().clone() for k, v in self._current_state().items()
            }

    @torch.no_grad()
    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None) -> None:
        cur = self._current_state()
        if runner.iter + 1 < self.begin_iter or self._updates == 0:
            self._shadow = {k: v.detach().clone() for k, v in cur.items()}
            if runner.iter + 1 >= self.begin_iter:
                self._updates = 1
            return
        for k, src_t in cur.items():
            avg = self._shadow[k]
            if k in self._param_keys and src_t.is_floating_point():
                avg.lerp_(src_t.detach(), self.momentum)
            else:
                avg.copy_(src_t.detach())
        self._updates += 1

    @torch.no_grad()
    def _swap(self) -> None:
        cur = self._current_state()
        for k, src_t in cur.items():
            avg = self._shadow[k]
            tmp = src_t.detach().clone()
            src_t.copy_(avg)
            avg.copy_(tmp)

    def before_val_epoch(self, runner) -> None:
        if self._updates > 0:
            self._swap()

    def after_val_epoch(self, runner, metrics=None) -> None:
        if self._updates > 0:
            self._swap()

    def before_test_epoch(self, runner) -> None:
        if self._updates > 0:
            self._swap()

    def after_test_epoch(self, runner, metrics=None) -> None:
        if self._updates > 0:
            self._swap()

    def before_save_checkpoint(self, runner, checkpoint: dict) -> None:
        cur = self._current_state()
        src_dict = self._shadow if self._updates > 0 else cur
        checkpoint["state_dict"] = {
            k: src_dict[k].detach().cpu().clone() for k in cur
        }
        checkpoint["ema_live_state_dict"] = {
            k: cur.get(k).detach().cpu().clone() for k in cur
        }
        checkpoint["ema_updates"] = self._updates

    def after_load_checkpoint(self, runner, checkpoint: dict) -> None:
        if not getattr(runner, "_resume", False):
            self._shadow = {
                k: v.detach().clone() for k, v in self._current_state().items()
            }
            return
        deploy = checkpoint.get("state_dict", {})
        live = checkpoint.get("ema_live_state_dict")
        if live is None:
            return
        for k, v in deploy.items():
            if k in self._shadow:
                self._shadow[k].copy_(
                    v.to(device=self._shadow[k].device, dtype=self._shadow[k].dtype)
                )
        checkpoint["state_dict"].update(live)
        self._updates = int(checkpoint.get("ema_updates", 1))
        self._restored = True
