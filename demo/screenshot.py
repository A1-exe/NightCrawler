#!/usr/bin/env python3
"""Run the demo in a terminal and draw what the terminal shows.

    demo/screenshot.py [architecture...]
    demo/screenshot.py targets

The script types `demo/run.sh <architecture>` into a tmux session, waits for the
end, and writes the captured screen to demo/screenshots/<architecture>.png.
Without arguments, it covers every architecture and the table of all of them.
`targets` draws the table of demo/targets.sh instead.
It needs tmux and Pillow.
"""
import pathlib
import re
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALL = "riscv64 riscv32 aarch64 arm x86_64 i386 mips mipsel mips64 mips64el mipsn32 mipsn32el".split()
COLUMNS = 132
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono%s.ttf"
SIZE = 16
BACKGROUND, BAR, TEXT = "#16181d", "#2a2e37", "#d7dae0"
COLORS = {31: "#ff6b6b", 32: "#8fd694", 33: "#e6c86e", 34: "#7aa7f0", 36: "#6fd3e8", 37: TEXT}


def capture(command):
    """The screen after `command`, with its colors, as a list of lines."""
    name = "nightcrawler-demo"
    tmux = lambda *args: subprocess.run(["tmux", "-L", name, *args], check=True, capture_output=True, text=True).stdout
    # A plain shell without start-up files gives the same prompt everywhere
    tmux("-f", "/dev/null", "new-session", "-d", "-x", str(COLUMNS), "-y", "60", "-c", str(ROOT), "env", "PS1=$ ", "bash", "--norc")
    try:
        time.sleep(0.5)
        tmux("send-keys", command, "Enter")
        for _ in range(600):
            time.sleep(0.2)
            # The shell shows its prompt again once the command ends
            if tmux("capture-pane", "-p").rstrip().endswith("\n$"):
                return tmux("capture-pane", "-p", "-e").rstrip().split("\n")[:-1]
        raise SystemExit(f"{command} did not end")
    finally:
        tmux("kill-server")


def draw(lines, title, path):
    fonts = [ImageFont.truetype(FONT % style, SIZE) for style in ("", "-Bold")]
    width, height, margin, bar = round(fonts[0].getlength("0")), SIZE + 6, 14, 34
    image = Image.new("RGB", (COLUMNS * width + 2 * margin, len(lines) * height + 2 * margin + bar), BACKGROUND)
    pen = ImageDraw.Draw(image)
    pen.rectangle((0, 0, image.width, bar), fill=BAR)
    pen.text((image.width / 2, bar / 2), title, font=fonts[0], fill=TEXT, anchor="mm")
    color, bold = TEXT, 0
    for row, line in enumerate(lines):
        column = 0
        for part in re.split(r"(\x1b\[[0-9;]*m)", line):
            if not part.startswith("\x1b"):
                for char in part:
                    pen.text((margin + column * width, bar + margin + row * height), char, font=fonts[bold], fill=color)
                    column += 1
                continue
            for code in map(int, part[2:-1].split(";") if part != "\x1b[m" else [0]):
                if code in (0, 39): color = TEXT
                if code == 0: bold = 0
                if code == 1: bold = 1
                color = COLORS.get(code, color)
    path.parent.mkdir(exist_ok=True)
    image.save(path, optimize=True)
    print(path.relative_to(ROOT))


names = sys.argv[1:] or ALL
if names == ["targets"]:
    draw(capture("demo/targets.sh"), "NightCrawler on published test programs", ROOT / "demo/screenshots/targets.png")
    sys.exit()
for name in names:
    draw(capture(f"demo/run.sh {name}"), f"NightCrawler on {name}", ROOT / f"demo/screenshots/{name}.png")
if len(names) > 1:
    # The table is the last thing on the screen
    screen = capture("demo/run.sh " + ("" if names == ALL else " ".join(names)))
    draw(screen[-len(names) - 1:], "NightCrawler on every architecture", ROOT / "demo/screenshots/all.png")
