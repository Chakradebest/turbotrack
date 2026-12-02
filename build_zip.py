"""Build the installable add-on zip:  python build_zip.py  ->  dist/turbotrack-<version>.zip

The zip has blender_manifest.toml at its root, so Blender 4.2+/5.x installs it
via Edit > Preferences > Get Extensions > (v) Install from Disk."""
import os, re, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "turbotrack")
version = re.search(r'^version = "([^"]+)"', open(os.path.join(SRC, "blender_manifest.toml")).read(), re.M).group(1)
os.makedirs(os.path.join(HERE, "dist"), exist_ok=True)
out = os.path.join(HERE, "dist", "turbotrack-%s.zip" % version)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(SRC):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith((".pyc", ".pyo")):
                continue
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, SRC))
print(out)
