"""Dependency installer, run as a separate process by Blender's Python:

    python install_deps.py <deps_dir> <status.json> <gpu: auto|cuda|cpu>

Installs PyTorch (CUDA build for NVIDIA GPUs), OpenCV and NumPy into a private
folder that only the TurboTrack solver process uses, so Blender's own Python
packages are never modified."""

import json
import os
import platform
import shutil
import subprocess
import sys
import time

CUDA_INDEXES = ["cu130", "cu129", "cu128", "cu126"]  # newest first; cu128+ needed for RTX 50xx


class Status:
    def __init__(self, path):
        self.path = path
        self.state = {"done": False, "error": None, "message": "Starting", "log": [], "started": time.time()}

    def set(self, **kw):
        self.state.update(kw)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f)
        for _ in range(20):
            try:
                os.replace(tmp, self.path)
                return
            except OSError:
                time.sleep(0.05)

    def log(self, line):
        line = line.rstrip()
        if not line:
            return
        print(line, flush=True)
        self.state["log"] = (self.state["log"] + [line])[-40:]
        self.set()


def has_nvidia():
    exe = shutil.which("nvidia-smi")
    if exe is None and platform.system() == "Windows":
        cand = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        exe = cand if os.path.exists(cand) else None
    if exe is None:
        return False
    try:
        out = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=20)
        return "GPU" in out.stdout
    except Exception:
        return False


def run(cmd, st, env=None):
    st.log("$ " + " ".join(cmd[1:]))
    kw = {}
    if platform.system() == "Windows":
        kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", env=env, **kw)
    for line in p.stdout:
        if any(k in line for k in ("Downloading", "Installing", "Successfully", "ERROR", "error", "Collecting")):
            st.log(line[:200])
    return p.wait()


def main():
    deps, status_path, gpu = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "auto")
    st = Status(status_path)
    os.makedirs(deps, exist_ok=True)
    py = sys.executable
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    try:
        st.set(message="Checking pip")
        if run([py, "-m", "pip", "--version"], st, env) != 0:
            st.set(message="Bootstrapping pip")
            if run([py, "-m", "ensurepip", "--upgrade", "--user"], st, env) != 0:
                run([py, "-m", "ensurepip", "--upgrade"], st, env)
        base = [py, "-m", "pip", "install", "--upgrade", "--target", deps, "--no-warn-script-location",
                "--prefer-binary"]

        use_cuda = gpu == "cuda" or (gpu == "auto" and has_nvidia())
        torch_ok = False
        if platform.system() == "Darwin":
            st.set(message="Installing PyTorch (Apple Metal)")
            torch_ok = run(base + ["torch"], st, env) == 0
        elif use_cuda:
            for idx in CUDA_INDEXES:
                st.set(message="Installing PyTorch with CUDA (%s) - about 3 GB, please wait" % idx)
                if run(base + ["torch", "--index-url", "https://download.pytorch.org/whl/%s" % idx], st, env) == 0:
                    torch_ok = True
                    break
        if not torch_ok:
            st.set(message="Installing PyTorch (CPU)")
            torch_ok = run(base + ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"], st, env) == 0
            if not torch_ok:
                torch_ok = run(base + ["torch"], st, env) == 0
        if not torch_ok:
            raise RuntimeError("PyTorch installation failed (see log)")

        st.set(message="Installing OpenCV + NumPy")
        if run(base + ["numpy", "opencv-python-headless"], st, env) != 0:
            raise RuntimeError("OpenCV installation failed (see log)")

        st.set(message="Verifying installation")
        check = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_env.py")
        out = subprocess.run([py, "-s", check, deps], capture_output=True, text=True, timeout=300, env=env)
        info = json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else {}
        if not info.get("ok"):
            raise RuntimeError("Verification failed: %s %s" % (info.get("error", ""), out.stderr[-500:]))
        st.set(done=True, message="Installed: %s" % info.get("summary", ""), info=info)
    except Exception as e:
        st.set(done=True, error=str(e), message="Installation failed: %s" % e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
