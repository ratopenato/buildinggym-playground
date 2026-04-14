"""
Compatibility shim for projects that expect the ``energyplus-core`` package.

On Apple Silicon macOS, building ``energyplus-core`` from source currently fails
inside EnergyPlus/Kiva vendored dependencies. This module forwards
``energyplus.core.pyenergyplus`` to the official EnergyPlus installation instead.
"""

from __future__ import annotations

import glob
import importlib
import os
from pathlib import Path
import sys
import functools

_ENV_VARS = (
    "ENERGYPLUS_ROOT",
    "ENERGYPLUS_HOME",
    "BUILDINGGYM_ENERGYPLUS_ROOT",
)


def _iter_candidate_roots():
    seen: set[Path] = set()

    for name in _ENV_VARS:
        value = os.environ.get(name)
        if not value:
            continue
        candidate = Path(value).expanduser()
        if candidate not in seen:
            seen.add(candidate)
            yield candidate

    for pattern in (
        "/Applications/EnergyPlus-*",
        str(Path("~/Applications/EnergyPlus-*").expanduser()),
        "/usr/local/EnergyPlus-*",
    ):
        for match in sorted(glob.glob(pattern), reverse=True):
            candidate = Path(match)
            if candidate not in seen:
                seen.add(candidate)
                yield candidate


def _find_install_root() -> Path | None:
    for candidate in _iter_candidate_roots():
        if (candidate / "pyenergyplus").is_dir():
            return candidate
    return None


_install_root = _find_install_root()
if _install_root is None:
    searched = [str(path) for path in _iter_candidate_roots()]
    searched_text = ", ".join(searched) if searched else "no candidate paths"
    raise ImportError(
        "Could not locate an EnergyPlus installation with a 'pyenergyplus' "
        "directory. Install official EnergyPlus 23.2 and set ENERGYPLUS_ROOT "
        f"to its install directory. Searched: {searched_text}"
    )

_install_root_str = str(_install_root)
if _install_root_str not in sys.path:
    sys.path.insert(0, _install_root_str)

pyenergyplus = importlib.import_module("pyenergyplus")
for _name in ("api", "datatransfer", "runtime", "state", "plugin", "common", "func"):
    importlib.import_module(f"pyenergyplus.{_name}")


def _patch_controllables_energyplus() -> None:
    """Work around repeated-run crashes in the macOS EnergyPlus Python API."""

    if sys.platform != "darwin":
        return

    try:
        from controllables.energyplus._kernel import Kernel
        from controllables.energyplus.events import (
            Context,
            EventManager,
            MessageContext,
            ProgressContext,
        )
    except ModuleNotFoundError:
        return

    if getattr(Kernel, "_buildinggym_reset_patch", False):
        return

    def _patched_reset(self):
        self.hooks.__call__("reset:pre")
        try:
            try:
                self.api.state_manager.delete_state(self.state)
            except Exception:
                pass
            self.state = self.api.state_manager.new_state()
        finally:
            self.hooks.__call__("reset:post")

    def _dynamic_core_callback_setters(self):
        def _ensure_exc(cb):
            @functools.wraps(cb)
            def cb_(*args, **kwargs):
                try:
                    return cb(*args, **kwargs)
                except Exception as e:
                    @self._core.hooks["run:post"].on
                    def _raise_exc(*args, __exc__=e, **kwargs):
                        self._core.hooks["run:post"].off(_raise_exc)
                        raise Exception from __exc__

                    self._core.stop()

            return cb_

        class _Dispatcher:
            def __init__(self, event):
                self._event = event

            def _message(self, m):
                self._event.__call__(
                    MessageContext(
                        event=self._event,
                        message=bytes.decode(m),
                    ),
                )

            def _progress(self, p):
                self._event.__call__(
                    ProgressContext(
                        event=self._event,
                        progress=p / 100,
                    ),
                )

            def _state(self, _):
                self._event.__call__(
                    Context(
                        event=self._event,
                    ),
                )

        setters = {
            "message": lambda event: self._core.api.runtime.callback_message(
                self._core.state,
                _ensure_exc(_Dispatcher(event)._message),
            ),
            "progress": lambda event: self._core.api.runtime.callback_progress(
                self._core.state,
                _ensure_exc(_Dispatcher(event)._progress),
            ),
        }

        runtime_callbacks = {
            "after_component_get_input": "callback_after_component_get_input",
            "after_new_environment_warmup_complete": "callback_after_new_environment_warmup_complete",
            "after_predictor_after_hvac_managers": "callback_after_predictor_after_hvac_managers",
            "after_predictor_before_hvac_managers": "callback_after_predictor_before_hvac_managers",
            "begin_new_environment": "callback_begin_new_environment",
            "begin_system_timestep_before_predictor": "callback_begin_system_timestep_before_predictor",
            "begin_zone_timestep_after_init_heat_balance": "callback_begin_zone_timestep_after_init_heat_balance",
            "begin_zone_timestep_before_init_heat_balance": "callback_begin_zone_timestep_before_init_heat_balance",
            "begin_zone_timestep_before_set_current_weather": "callback_begin_zone_timestep_before_set_current_weather",
            "end_system_sizing": "callback_end_system_sizing",
            "end_system_timestep_after_hvac_reporting": "callback_end_system_timestep_after_hvac_reporting",
            "end_system_timestep_before_hvac_reporting": "callback_end_system_timestep_before_hvac_reporting",
            "end_zone_sizing": "callback_end_zone_sizing",
            "end_zone_timestep_after_zone_reporting": "callback_end_zone_timestep_after_zone_reporting",
            "end_zone_timestep_before_zone_reporting": "callback_end_zone_timestep_before_zone_reporting",
            "inside_system_iteration_loop": "callback_inside_system_iteration_loop",
            "register_external_hvac_manager": "callback_register_external_hvac_manager",
            "unitary_system_sizing": "callback_unitary_system_sizing",
        }

        for ref, attr_name in runtime_callbacks.items():
            setters[ref] = (
                lambda attr_name: (
                    lambda event: getattr(self._core.api.runtime, attr_name)(
                        self._core.state,
                        _ensure_exc(_Dispatcher(event)._state),
                    )
                )
            )(attr_name)

        return setters

    Kernel.reset = _patched_reset
    Kernel._buildinggym_reset_patch = True
    EventManager._core_callback_setters = property(_dynamic_core_callback_setters)


_patch_controllables_energyplus()

__all__ = ["pyenergyplus"]
