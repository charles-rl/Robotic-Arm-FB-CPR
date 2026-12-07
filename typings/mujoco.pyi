"""Permissive stub for the ``mujoco`` package.

mujoco 4.1.0 ships no ``py.typed`` marker and no ``.pyi`` files: its whole public API
(``MjModel``, ``MjData``, ``mj_step``, ``mj_name2id``, ``mjtObj``, ``mju_quat2Mat``, ``viewer`` …)
comes from compiled extension modules (``mujoco._functions``, ``mujoco._constants``,
``mujoco._enums``), so a type checker resolves ``import mujoco`` to an almost empty module and then
reports every ``mujoco.X`` access as an unknown attribute (45+ findings in ``src/environment.py``
alone).

This module-level ``__getattr__`` makes every attribute of ``mujoco`` resolve to ``Any``, which
matches reality (the bindings are untyped) without suppressing attribute checks in our own code.
See https://mujoco.readthedocs.io/en/stable/pythonbinding.html for the actual API.
"""

from typing import Any

def __getattr__(name: str) -> Any: ...
