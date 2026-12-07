"""Create internal contact sheets without changing scientific figure assets."""
from pathlib import Path
import argparse
import math
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps


def sheets(paths, destination, prefix, width=1200, height=1000, per_sheet=4):
    destination.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("arial.ttf", 22)
    for offset in range(0, len(paths), per_sheet):
        subset = paths[offset:offset+per_sheet]
        canvas = Image.new("RGB", (width * 2, height * math.ceil(len(subset) / 2)), "#e4e6e8")
        draw = ImageDraw.Draw(canvas)
        for j, path in enumerate(subset):
            x, y = (j % 2) * width, (j // 2) * height
            label = f"{offset+j+1}. {path.name}"
            # Long diagnostic filenames are split rather than clipped.
            lines = [label[i:i+75] for i in range(0, len(label), 75)]
            draw.multiline_text((x+12, y+6), "\n".join(lines), font=font, fill="black", spacing=3)
            with Image.open(path) as source:
                preview = ImageOps.contain(source.convert("RGB"), (width-20, height-85))
            canvas.paste(preview, (x+(width-preview.width)//2, y+75))
        name = destination / f"{prefix}_{offset//per_sheet+1:02d}.png"
        canvas.save(name)
        print(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".audit_work/previews"))
    args = parser.parse_args()
    if args.figures:
        sheets(sorted(args.figures.glob("*.png")), args.output, "figures")
    if args.pdf_dir:
        for pdf in sorted(args.pdf_dir.glob("*.pdf")):
            folder = args.output / pdf.stem
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.run(["pdftoppm", "-png", "-scale-to", "1800", str(pdf), str(folder / "page")], check=True)
            sheets(sorted(folder.glob("page-*.png")), folder, "pages", width=1000, height=1480)
