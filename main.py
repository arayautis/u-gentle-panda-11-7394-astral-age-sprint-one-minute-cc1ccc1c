"""Astral Age Sprint — entrypoint (program/v1).

Copies the pre-rendered sheet of 8 stills (keyframes.jpg, made from
video.mp4 with the exact ffmpeg commands in the kit RULES.txt) to the
make.fun output directory as entry.png and prints its path.

Standard library only. The video itself is made by generate_video.py
(ffmpeg + PIL + numpy, all visuals and audio generated in code).
"""

import os
import shutil


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    sheet = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(sheet):
        raise SystemExit(
            "keyframes.jpg not found next to main.py; "
            "run generate_video.py first to render video.mp4 + keyframes.jpg")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
    print(out)


if __name__ == "__main__":
    main()
