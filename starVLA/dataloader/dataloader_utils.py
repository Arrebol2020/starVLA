from __future__ import annotations


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_dataloader_kwargs(data_cfg, default_num_workers: int = 4) -> dict:
    """Build torch DataLoader throughput kwargs from a dataset config.

    Existing configs stay compatible because all fields are optional and default
    to the previous hard-coded behavior.
    """

    num_workers = int(_cfg_get(data_cfg, "num_workers", default_num_workers))
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(_cfg_get(data_cfg, "pin_memory", False)),
        "drop_last": bool(_cfg_get(data_cfg, "drop_last", False)),
    }

    if num_workers > 0:
        prefetch_factor = _cfg_get(data_cfg, "prefetch_factor", None)
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["persistent_workers"] = bool(
            _cfg_get(data_cfg, "persistent_workers", False)
        )

    timeout = _cfg_get(data_cfg, "timeout", None)
    if timeout is not None:
        kwargs["timeout"] = float(timeout)

    return kwargs
