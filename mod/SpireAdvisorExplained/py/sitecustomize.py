"""Zero-touch runtime hook for Spire Advisor Explained.

Loaded automatically by Python when SpireAdvisorExplained.dll prepends this directory
to PYTHONPATH before SpireAdvisor spawns advisor_server.py. Never modifies any file
inside SpireAdvisor, ensuring full compatibility with Steam Workshop and future updates.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import logging
import os
import sys
import threading
from typing import Any

log = logging.getLogger("spire_xai.hook")

_HOOK_INSTALLED = False
_PATCHED_MODULES: set[str] = set()
_TL = threading.local()


def _is_advisor_server_process() -> bool:
    if not sys.argv:
        return False
    prog = os.path.basename(str(sys.argv[0])).lower()
    return prog == "advisor_server.py"


def _patch_tokenizer_and_model(infer_mod: Any) -> None:
    if "core" in _PATCHED_MODULES:
        return
    _PATCHED_MODULES.add("core")

    from spire.model import SpireNet
    from spire.tokenize import Tokenizer

    orig_encode_batch = Tokenizer.encode_batch

    def _wrapped_encode_batch(self: Any, frames: Any, *args: Any, **kwargs: Any) -> Any:
        enc = orig_encode_batch(self, frames, *args, **kwargs)
        if getattr(_TL, "active", False) and getattr(_TL, "enc", None) is None:
            _TL.enc = enc
            try:
                _TL.frame = frames[0] if frames else None
            except Exception:
                _TL.frame = None
        return enc

    Tokenizer.encode_batch = _wrapped_encode_batch  # type: ignore[method-assign]

    orig_forward = SpireNet.forward

    def _wrapped_forward(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig_forward(self, batch, *args, **kwargs)
        if getattr(_TL, "active", False) and getattr(_TL, "captured", None) is None:
            _TL.captured = (batch, out)
        return out

    SpireNet.forward = _wrapped_forward  # type: ignore[method-assign]


def _patch_infer_module(infer_mod: Any) -> None:
    if "infer" in _PATCHED_MODULES:
        return
    _PATCHED_MODULES.add("infer")

    try:
        import numpy as np
        import xai_mod

        _patch_tokenizer_and_model(infer_mod)

        AdvisorEngine = infer_mod.AdvisorEngine
        bf16_fn = getattr(infer_mod, "_bf16_autocast_enabled", lambda dev: False)

        orig_init = AdvisorEngine.__init__

        def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            try:
                port = int(os.environ.get("SPIRE_XAI_PORT", str(xai_mod.DEFAULT_XAI_PORT)))
                if port > 0:
                    xai_mod.start_xai_server(host="127.0.0.1", port=port)
            except Exception as e:
                log.warning("Spire Advisor Explained API startup failed: %s", e)

        AdvisorEngine.__init__ = _wrapped_init

        orig_infer = AdvisorEngine.infer

        def _wrapped_infer(self: Any, *args: Any, **kwargs: Any) -> Any:
            _TL.active = True
            _TL.enc = None
            _TL.frame = None
            _TL.captured = None
            try:
                resp = orig_infer(self, *args, **kwargs)
            finally:
                enc = getattr(_TL, "enc", None)
                frame = getattr(_TL, "frame", None)
                captured = getattr(_TL, "captured", None)
                _TL.active = False
                _TL.enc = None
                _TL.frame = None
                _TL.captured = None

            try:
                if enc is not None and frame is not None and captured is not None and isinstance(resp, dict):
                    dev_batch, out = captured
                    m = self.model
                    sample = enc.sample(0)
                    # Attach the exact post-history row from dev_batch to sample
                    if "history" in dev_batch:
                        sample.history = dev_batch["history"][0].detach().cpu().numpy().copy()

                    n_act = int(frame.n_actions)
                    if "logits" in out:
                        raw_logits = out["logits"][0, :n_act].float().cpu().numpy().copy()
                    else:
                        raw_logits = np.full(n_act, -1e9, dtype=np.float32)
                    # Overwrite with exact pre-CycleBan logits recorded by SpireAdvisor in resp["actions"]
                    for act in resp.get("actions", ()):
                        r = int(act["row"])
                        if 0 <= r < n_act and "logit" in act:
                            raw_logits[r] = float(act["logit"])

                    xai_mod.get_controller().on_decision(
                        engine=self,
                        model=m,
                        frame=frame,
                        sample=sample,
                        dev_batch=dev_batch,
                        out=out,
                        resp=resp,
                        raw_logits=raw_logits,
                        bf16_enabled=bool(bf16_fn(m.device)),
                    )
            except Exception as e:
                log.debug("Spire Advisor Explained on_decision hook skipped: %s", e)

            return resp

        AdvisorEngine.infer = _wrapped_infer
        log.info("Spire Advisor Explained zero-touch hook attached to infer.AdvisorEngine")
    except Exception as e:
        log.warning("Spire Advisor Explained hook failed to attach: %s", e)


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any) -> None:
        self._orig = orig_loader

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig.exec_module(module)
        _patch_infer_module(module)


class _InferHookFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != "infer" or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader)
                    return spec
            return None
        finally:
            self._in_find = False


def _install_hook() -> None:
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED or not _is_advisor_server_process():
        return
    _HOOK_INSTALLED = True
    if "infer" in sys.modules:
        _patch_infer_module(sys.modules["infer"])
    else:
        sys.meta_path.insert(0, _InferHookFinder())


_install_hook()
