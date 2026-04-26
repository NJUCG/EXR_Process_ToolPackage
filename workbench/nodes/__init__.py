"""Plug-in node package for the process_exr workbench.

任意放入本目录（或子目录）的 ``*.py`` 文件，只要导出
``def register(registry: ServiceRegistry) -> None`` 函数，就会被
``services.get_default_registry()`` 自动发现并加载。

约定：

* 模块名以下划线 ``_`` 开头的会被忽略，方便放置共享辅助代码。
* ``register`` 函数会在所有内置节点注册完成后被调用，
  因此可以覆盖或扩展已有的服务定义。
* 任何加载失败的插件都会被记录到 stderr，但不会阻断主进程。
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from process_exr.workbench.services import ServiceRegistry


log = logging.getLogger(__name__)


def iter_plugin_modules() -> Iterable[str]:
    """枚举本包下所有候选插件模块名。"""
    for module_info in pkgutil.iter_modules(__path__, prefix=__name__ + "."):
        short_name = module_info.name.rsplit(".", 1)[-1]
        if short_name.startswith("_"):
            continue
        yield module_info.name


def load_plugins(registry: "ServiceRegistry") -> None:
    """扫描 ``process_exr.workbench.nodes`` 下的插件并调用其 ``register``。"""
    for module_name in iter_plugin_modules():
        try:
            module = importlib.import_module(module_name)
        except Exception:  # pragma: no cover - 防御性
            log.exception("加载插件失败: %s", module_name)
            continue
        register = getattr(module, "register", None)
        if not callable(register):
            continue
        try:
            register(registry)
        except Exception:  # pragma: no cover - 防御性
            log.exception("插件 %s 的 register() 抛出异常", module_name)


__all__ = ["iter_plugin_modules", "load_plugins"]
