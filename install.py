"""Installs the skill and, if you want, the picture helper.

python install.py                    into ~/.config/opencode/skills/blender-sequential-modeling
python install.py --vision           the same, plus the picture helper (cuts objects out of any photo; downloads two image models)
python install.py --target FOLDER    somewhere else
python install.py --force            replace an installed version; the old one is kept beside it as a backup
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "blender-sequential-modeling"


def install(target, force):
    if os.path.exists(target) and os.listdir(target):
        if not force:
            sys.exit(f"{target} already exists. Run again with --force to replace it (the old version is kept as a backup).")
        # outside the skills folder, or the backup would show up as a second skill
        backup = os.path.join(os.path.dirname(os.path.dirname(target)), f"{os.path.basename(target)}-backup-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.move(target, backup)
        print("old version kept in", backup)
    shutil.copytree(os.path.join(HERE, "skill"), target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    # the guide gives full paths, because the Python inside Blender knows no other way to find the kit
    p = os.path.join(target, "SKILL.md")
    with open(p, encoding="utf-8") as f:
        t = f.read()
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(t.replace("{{SKILL_DIR}}", target.replace("\\", "/")))
    print("skill installed in", target)


def vision(target):
    home = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache"), "BlenderMcp", "vision")
    env = os.path.join(home, ".venv")
    exe = os.path.join(env, *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")))
    if not os.path.exists(exe):
        subprocess.run([sys.executable, "-m", "venv", env], check=True)
    subprocess.run([exe, "-m", "pip", "install", "--quiet", "onnxruntime", "numpy", "scipy", "pillow"], check=True)
    subprocess.run([exe, os.path.join(target, "scripts", "vision.py"), "setup"], check=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--target", default=os.path.join(os.path.expanduser("~"), ".config", "opencode", "skills", NAME))
    a.add_argument("--vision", action="store_true")
    a.add_argument("--force", action="store_true")
    a = a.parse_args()
    a.target = os.path.abspath(os.path.expanduser(a.target))
    install(a.target, a.force)
    if a.vision:
        vision(a.target)
    print("Restart OpenCode so that it finds the skill.")