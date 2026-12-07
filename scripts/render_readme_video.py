import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DURATION = 1280, 720, 24, 20
INK = "#172B4D"
MUTED = "#607086"
BLUE = "#257DE0"
ORANGE = "#F47230"
TEAL = "#00A88F"
PURPLE = "#7661C8"
GRID = "#E4EAF2"
WHITE = "#FFFFFF"
FONTS = {}


def font(size):
    if size not in FONTS:
        FONTS[size] = ImageFont.load_default(size=size)
    return FONTS[size]


def text(draw, xy, value, size=24, fill=INK, anchor=None):
    draw.text(xy, value, font=font(size), fill=fill, anchor=anchor)


def card(draw, bounds, fill="#F5F8FC", outline=GRID, radius=18):
    draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=outline, width=2)


def ease(value):
    value = max(0, min(1, value))
    return value * value * (3 - 2 * value)


def arrow(draw, start, end, color=MUTED, progress=1):
    x, y = start
    xx, yy = end
    draw.line((x, y, xx, yy), fill=color, width=3)
    draw.polygon(((xx, yy), (xx - 10, yy - 6), (xx - 10, yy + 6)), fill=color)
    p = progress % 1
    px, py = x + (xx - x) * p, y + (yy - y) * p
    draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color)


def sensor(draw, x, y, name, kind, disabled=False, size=142):
    palettes = {
        "optical": ("#669363", "#B6C7A1", "#D7BD8B", "#679DBA"),
        "sar": ("#1E354B", "#6F899F", "#B5C6D3", "#DCE5EB"),
    }
    colors = palettes[kind]
    card(draw, (x, y, x + size, y + size), WHITE)
    for row in range(6):
        for col in range(6):
            shade = "#EEF1F5" if disabled else colors[(row * 3 + col * 7 + row * col) % 4]
            q = (size - 16) / 6
            draw.rectangle((x + 8 + col * q, y + 8 + row * q,
                            x + 7 + (col + 1) * q, y + 7 + (row + 1) * q), fill=shade)
    if disabled:
        draw.line((x + 35, y + 35, x + size - 35, y + size - 35), fill="#A6B2C1", width=5)
        draw.line((x + 35, y + size - 35, x + size - 35, y + 35), fill="#A6B2C1", width=5)
    text(draw, (x + size / 2, y + size + 22), name, 23, MUTED, "mm")


def header(draw, title, subtitle, scene, seconds):
    text(draw, (48, 34), "MULTIMODAL FUSION  /  REMOTE SENSING", 19, BLUE)
    text(draw, (48, 79), title, 39)
    text(draw, (48, 134), subtitle, 22, MUTED)
    for index in range(4):
        color = (BLUE, TEAL, ORANGE, PURPLE)[index] if index == scene else GRID
        draw.rounded_rectangle((48 + index * 296, 668, 48 + index * 296 + 278, 673), 3, fill=color)
    text(draw, (48, 691), "EarthDial-Mini  |  Qwen + InternVL", 17, MUTED)
    text(draw, (1232, 691), f"{seconds:02d}s / 20s", 17, MUTED, "ra")


def scene_inputs(draw, local):
    header(draw, "Two sensors. One question.", "Which evidence shapes the answer?", 0, int(local))
    sensor(draw, 70, 235, "Optical", "optical")
    sensor(draw, 250, 235, "SAR", "sar")
    card(draw, (70, 465, 422, 535), "#FFF4E8", "#F1D5BE")
    text(draw, (94, 486), "Question + sensor metadata", 22, ORANGE)
    arrow(draw, (425, 320), (548, 320), BLUE, local / 1.4)
    card(draw, (558, 232, 803, 437), "#F0EEFB", "#B6ADD9")
    text(draw, (680, 283), "Vision-language", 28, PURPLE, "mm")
    text(draw, (680, 327), "model", 32, PURPLE, "mm")
    arrow(draw, (422, 500), (550, 500), ORANGE, local / 1.2)
    draw.line((550, 500, 680, 500, 680, 443), fill=ORANGE, width=3)
    arrow(draw, (815, 320), (903, 320), PURPLE, local / 1.3)
    card(draw, (916, 232, 1232, 437), WHITE)
    text(draw, (937, 263), "Illustrative question", 21, MUTED)
    text(draw, (937, 302), "What is the land cover?", 23)
    answer = "Answer: farmland"
    text(draw, (937, 367), answer[:int(ease((local - 1.3) / 1.4) * len(answer))], 27, TEAL)
    text(draw, (48, 606), "Schematic sensor tiles and example answer illustrate the experiment.", 20, MUTED)


def scene_recipes(draw, local):
    header(draw, "Change the recipe. Keep the question.", "Adaptation controls metadata and the balance of training data.", 1, int(local + 5))
    specs = (
        ("v1", "Images + question", "Metadata removed", BLUE, "#EDF5FF"),
        ("v2", "Add metadata", "Mixed sensor data", ORANGE, "#FFF1E7"),
        ("v3", "Emphasize pairs", "Paired sampling x3", TEAL, "#E7F7F1"),
        ("v4", "Paired-only", "Qwen evaluation saved", PURPLE, "#F1EEFC"),
    )
    for index, (version, title, sub, color, bg) in enumerate(specs):
        x = 48 + index * 300
        y = 222 + round((1 - ease(local / 1.1 - index * .15)) * 30)
        card(draw, (x, y, x + 280, y + 290), bg, color)
        text(draw, (x + 22, y + 26), version, 37, color)
        text(draw, (x + 22, y + 101), title, 25, INK)
        text(draw, (x + 22, y + 153), sub, 19, MUTED)
        card(draw, (x + 22, y + 207, x + 258, y + 266), WHITE, color, 12)
        text(draw, (x + 140, y + 236), "LoRA  |  rank 32", 23, color, "mm")
    text(draw, (48, 588), "Start from a zero-shot checkpoint, then compare the saved adapters.", 23, MUTED)


def scene_scores(draw, local, scores):
    header(draw, "Fine-tuning improves answer scores.", "Same 168 paired records  |  full optical + SAR input  |  token F1", 2, int(local + 10))
    for index, model in enumerate(("qwen", "internvl")):
        x = 48 + index * 618
        color = BLUE if model == "qwen" else ORANGE
        text(draw, (x, 208), "Qwen" if model == "qwen" else "InternVL", 29, color)
        for j, (version, label) in enumerate((("zero_shot", "Zero-shot"), ("v2", "v2"))):
            value = scores[model, version]["full"]
            y = 281 + j * 110
            text(draw, (x, y), label, 23, MUTED)
            length = value / .6 * 384 * ease(local / 1.6)
            draw.rounded_rectangle((x + 130, y - 4, x + 130 + max(1, length), y + 37), 6, fill=color)
            text(draw, (x + 134 + length, y + 51), f"{value:.3f}", 26, color)
        gain = scores[model, "v2"]["full"] - scores[model, "zero_shot"]["full"]
        text(draw, (x, 517), f"+{gain:.3f} F1", 35, color)
    text(draw, (48, 604), "Weighted means across 100 localization, 66 VQA, and 2 captioning records.", 20, MUTED)


def scene_ablation(draw, local, scores):
    header(draw, "What changes when the images disappear?", "Blank both images  |  keep question + metadata  |  same v2 checkpoint", 3, int(local + 15))
    blank = local > 1.2
    sensor(draw, 63, 225, "Optical", "optical", blank, 118)
    sensor(draw, 218, 225, "SAR", "sar", blank, 118)
    card(draw, (60, 422, 340, 496), "#FFF4E8", "#F1D5BE")
    text(draw, (82, 446), "Question + metadata", 22, ORANGE)
    text(draw, (60, 553), "Inputs held fixed", 21, MUTED)
    text(draw, (530, 220), "v2 answer score", 25, INK)
    for index, model in enumerate(("qwen", "internvl")):
        color = BLUE if model == "qwen" else ORANGE
        y = 286 + index * 125
        full, no_image = scores[model, "v2"]["full"], scores[model, "v2"]["blank"]
        value = full + (no_image - full) * ease((local - 1.2) / .9)
        text(draw, (530, y), "Qwen" if model == "qwen" else "InternVL", 24, color)
        text(draw, (820, y + 18), f"{value:.3f}", 48, color, "mm")
        text(draw, (974, y + 19), "images blank" if blank else "full input", 21, MUTED, "mm")
    if local > 2.8:
        text(draw, (530, 561), "Higher scores can coexist with small", 27, PURPLE)
        text(draw, (530, 600), "average gains from visual evidence.", 27, PURPLE)
    else:
        text(draw, (530, 561), "Inspect image reliance alongside performance.", 23, MUTED)
    text(draw, (60, 608), "v2  |  168 paired records", 19, MUTED)


def render(out, source):
    data = json.loads(source.read_text())
    scores = {(r["model"], r["version"]): r for r in data["paired_ablations"]}
    assert all(r["n"] == 168 for r in scores.values())
    out.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out / "experiment-master.mp4")]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    contact = []
    preview = []
    for frame_index in range(DURATION * FPS):
        time = frame_index / FPS
        scene = min(3, int(time // 5))
        local = time - scene * 5
        image = Image.new("RGB", (W, H), WHITE)
        draw = ImageDraw.Draw(image)
        if scene == 0:
            scene_inputs(draw, local)
        elif scene == 1:
            scene_recipes(draw, local)
        elif scene == 2:
            scene_scores(draw, local, scores)
        else:
            scene_ablation(draw, local, scores)
        if frame_index in (72, 192, 312, 456):
            image.save(out / f"scene-{scene + 1}.png")
            contact.append(image.resize((640, 360), Image.Resampling.LANCZOS))
        process.stdin.write(image.tobytes())
        if frame_index % 6 == 0:
            preview.append(image.resize((480, 270), Image.Resampling.LANCZOS))
    process.stdin.close()
    if process.wait():
        raise RuntimeError("Video encoding failed")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(out / "experiment-master.mp4"),
                    "-vf", "scale=960:540", "-r", "16", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out / "experiment.mp4")], check=True)
    (out / "experiment-master.mp4").unlink()
    sheet = Image.new("RGB", (1280, 720), WHITE)
    for index, image in enumerate(contact):
        sheet.paste(image, ((index % 2) * 640, (index // 2) * 360))
    sheet.save(out / "contact-sheet.png")
    palette = sheet.quantize(colors=80)
    preview = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in preview]
    preview[0].save(out / "experiment-preview.gif", save_all=True, append_images=preview[1:],
                    duration=250, loop=0, optimize=True, disposal=1)
    print(json.dumps({p.name: p.stat().st_size for p in out.iterdir()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("docs/figures/data.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/media"))
    args = parser.parse_args()
    render(args.out, args.data)
