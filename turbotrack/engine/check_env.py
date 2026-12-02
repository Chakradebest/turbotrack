"""Print a JSON line describing the solver environment.
Usage: python check_env.py <deps_dir>"""

import json
import os
import sys


def main():
    deps = sys.argv[1] if len(sys.argv) > 1 else None
    if deps and os.path.isdir(deps):
        sys.path.insert(0, deps)
    info = {"ok": False, "python": sys.version.split()[0]}
    try:
        import numpy
        info["numpy"] = numpy.__version__
        import cv2
        info["opencv"] = cv2.__version__
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        dev = "CPU"
        if info["cuda"]:
            dev = torch.cuda.get_device_name(0)
            # make sure kernels exist for this GPU (e.g. RTX 50xx needs CUDA 12.8+ builds)
            x = torch.ones(64, device="cuda", dtype=torch.float64)
            float((x * 2).sum())
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            dev = "Apple Metal (MPS)"
        info["device"] = dev
        info["ok"] = True
        info["summary"] = "%s | PyTorch %s | OpenCV %s" % (dev, torch.__version__, cv2.__version__)
    except Exception as e:
        info["error"] = "%s: %s" % (e.__class__.__name__, e)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
