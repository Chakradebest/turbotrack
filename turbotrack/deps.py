"""Locating / checking / installing the solver's Python dependencies.

Everything heavy runs in child processes so Blender never blocks."""

import json
import os
import platform
import subprocess
import sys
import tempfile
import threading

import bpy

ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")

_env_info = {"checked": False, "running": False, "info": None}


def python_exe():
    return sys.executable


def addon_prefs():
    addon = bpy.context.preferences.addons.get(__package__)
    return addon.preferences if addon else None


def deps_dir():
    prefs = addon_prefs()
    if prefs is not None and prefs.deps_path.strip():
        return bpy.path.abspath(prefs.deps_path.strip())
    return bpy.utils.user_resource("SCRIPTS", path="turbotrack_deps", create=True)


def subprocess_kwargs():
    kw = {}
    if platform.system() == "Windows":
        # no console window; slightly lower priority keeps Blender's UI smooth
        kw["creationflags"] = 0x08000000 | 0x00004000  # CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
    return kw


def clean_env():
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
        env.pop(k, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["KMP_BLOCKTIME"] = "0"
    return env


def env_info():
    return _env_info


def check_env_async(force=False):
    """Run check_env.py in a thread (import torch takes a few seconds)."""
    if _env_info["running"] or (_env_info["checked"] and not force):
        return

    def work():
        _env_info["running"] = True
        try:
            out = subprocess.run([python_exe(), "-s", os.path.join(ENGINE_DIR, "check_env.py"), deps_dir()],
                                 capture_output=True, text=True, timeout=300, env=clean_env(),
                                 **subprocess_kwargs())
            lines = out.stdout.strip().splitlines()
            _env_info["info"] = json.loads(lines[-1]) if lines else {"ok": False, "error": out.stderr[-400:]}
        except Exception as e:
            _env_info["info"] = {"ok": False, "error": str(e)}
        finally:
            _env_info["checked"] = True
            _env_info["running"] = False
            _redraw_all()

    threading.Thread(target=work, daemon=True).start()


def _redraw_all():
    def _do():
        try:
            for win in bpy.context.window_manager.windows:
                for area in win.screen.areas:
                    area.tag_redraw()
        except Exception:
            pass
        return None
    try:
        bpy.app.timers.register(_do, first_interval=0.01)
    except Exception:
        pass


# ---------------------------------------------------------------- installer

class _Installer:
    proc = None
    status_path = None
    state = None


def install_running():
    return _Installer.proc is not None and _Installer.proc.poll() is None


def install_state():
    if _Installer.status_path and os.path.exists(_Installer.status_path):
        try:
            with open(_Installer.status_path, "r", encoding="utf-8") as f:
                _Installer.state = json.load(f)
        except Exception:
            pass
    return _Installer.state


def start_install(gpu="auto"):
    if install_running():
        return
    status = os.path.join(tempfile.gettempdir(), "turbotrack_install_status.json")
    if os.path.exists(status):
        os.remove(status)
    _Installer.status_path = status
    _Installer.state = {"message": "Starting installer...", "done": False, "log": []}
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    _Installer.proc = subprocess.Popen(
        [python_exe(), os.path.join(ENGINE_DIR, "install_deps.py"), deps_dir(), status, gpu],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, **subprocess_kwargs())
