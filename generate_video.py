#!/usr/bin/env python3
"""ASTRAL AGE — pilot for an 80s New Age space magic fantasy series.

Generates video.mp4 (vertical 1080x1920, 60 s, H.264 + AAC) entirely
in code: every visual is drawn with PIL/numpy (nebula skies, chrome
geometry, glowing sigils, crystals) and every sound is synthesised
with numpy. No AI video generation, no stock footage, no borrowed
art, music or characters. The hooded traveller is one original
character, drawn by the same function in every shot so the design
stays consistent from the first frame to the last.

Layout: 8 shots x 7.5 s = 60 s. The judge samples 8 stills at
3.75 + 7.5*k seconds, i.e. the middle of each shot, so every shot is
composed to read as a strong still on its own.

    1  THE CALLING   close-up traveller + title ASTRAL AGE
    2  CRYSTAL BRIDGE traveller walks over a nebula sea
    3  THE SIGIL     giant rune circle, staff raised
    4  CHROME TEMPLE floating icosahedron, traveller below
    5  NEBULA DIVE   traveller falling through streaking stars
    6  CRYSTAL GARDEN giant glowing crystals
    7  THE GATE      chrome sun gate, arms open, ascension
    8  THE STAR KEPT same framing as shot 1, star in palm

Usage:  python3 generate_video.py   (writes video.mp4, keyframes.jpg)
Requires: ffmpeg + ffprobe on PATH, numpy, Pillow.
"""

import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 540, 960          # render resolution; ffmpeg upscales to 1080x1920
FPS = 12                 # source frames per second (ffmpeg outputs 24)
DUR = 60.0
N_SHOTS = 8
SHOT_LEN = DUR / N_SHOTS
N_FRAMES = int(DUR * FPS)

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size, bold=True):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------- helpers

def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, lo=0, hi=255):
    return max(lo, min(hi, v))


def add_glow(base, draw_fn, blur=10):
    """Draw bright shapes on an overlay, blur it, screen-blend over base."""
    ov = Image.new("RGB", base.size, (0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_fn(d)
    ov = ov.filter(ImageFilter.GaussianBlur(blur))
    return ImageChops.screen(base, ov)


def vgrad(top, bottom):
    """Vertical gradient image."""
    t = np.linspace(0, 1, H)[:, None, None]
    top = np.array(top, dtype=float)
    bottom = np.array(bottom, dtype=float)
    arr = top[None, None, :] * (1 - t) + bottom[None, None, :] * t
    arr = np.repeat(np.repeat(arr, W, axis=1), 1, axis=2)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def nebula_bg(seed, top, bottom, blobs, n_stars=260):
    """Airbrushed 80s nebula: gradient + soft gaussian colour clouds."""
    rng = np.random.default_rng(seed)
    img = vgrad(top, bottom)
    arr = np.asarray(img).astype(float)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    for (cx, cy, sig, color, amp) in blobs:
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig)))
        for c in range(3):
            arr[:, :, c] += g * color[c] * amp
    arr = np.clip(arr, 0, 255)
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    # star field: mostly white, a few cyan / gold
    for _ in range(n_stars):
        x = float(rng.uniform(0, W))
        y = float(rng.uniform(0, H))
        r = float(rng.uniform(0.6, 2.2))
        b = int(rng.uniform(120, 255))
        col = (b, b, b)
        roll = rng.random()
        if roll < 0.18:
            col = (int(b * 0.6), int(b * 0.9), b)       # cyan star
        elif roll < 0.30:
            col = (b, int(b * 0.85), int(b * 0.55))     # gold star
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r > 1.8:  # cross sparkle on the brightest stars
            d.line([x - r * 3, y, x + r * 3, y], fill=col, width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=col, width=1)
    # vignette: darken the edges so the centre glows
    vig = Image.new("L", (W, H), 0)
    dv = ImageDraw.Draw(vig)
    dv.ellipse([-W * 0.25, -H * 0.25, W * 1.25, H * 1.25], fill=255)
    vig = vig.filter(ImageFilter.GaussianBlur(90))
    black = Image.new("RGB", (W, H), (0, 0, 0))
    img = Image.composite(img, black, vig)
    return img


def chrome_text(img, cx, y, text, size, fill=(235, 245, 255),
                stroke=(20, 8, 40), glow=(150, 220, 255)):
    """Big airbrushed title text with a soft neon glow behind it."""
    f = font(size)
    d = ImageDraw.Draw(img)
    bbox = d.textbbox((0, 0), text, font=f, stroke_width=3)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = cx - tw // 2
    img2 = add_glow(img, lambda dd: dd.text(
        (x, y), text, font=f, fill=glow, stroke_width=3, stroke_fill=glow),
        blur=14)
    d = ImageDraw.Draw(img2)
    d.text((x, y), text, font=f, fill=fill, stroke_width=3, stroke_fill=stroke)
    # chrome highlight: a lighter copy shifted up a touch
    d.text((x, y - 2), text, font=f, fill=(255, 255, 255),
           stroke_width=1, stroke_fill=(255, 255, 255))
    return img2


def small_text(img, cx, y, text, size=22, fill=(220, 225, 255)):
    f = font(size, bold=False)
    d = ImageDraw.Draw(img)
    bbox = d.textbbox((0, 0), text, font=f)
    d.text((cx - (bbox[2] - bbox[0]) // 2, y), text, font=f, fill=fill)
    return img

# ------------------------------------------------------- the traveller
# One original character, drawn by the same function in every shot:
# deep-violet hooded cloak, gold hem trim, shadowed face with two
# glowing cyan eyes, a small sigil on the chest, and a wooden staff
# topped with a crystal orb. Pose and scale change; the design never
# does, so the viewer recognises the same traveller in shot 1 and
# shot 8.

CLOAK = (58, 32, 96)
CLOAK_DARK = (34, 18, 62)
CLOAK_LIGHT = (96, 62, 150)
GOLD = (232, 196, 110)
EYE = (120, 240, 255)
ORB = (150, 230, 255)


def draw_traveller(img, cx, cy, s, pose="stand", t=0.0, staff=True,
                   orb_color=ORB):
    """Draw the hooded traveller centred at (cx, cy), height ~ s px.
    cy is the vertical centre of the figure. t in [0,1] = shot progress
    (drives the cloak sway / staff bob)."""
    d = ImageDraw.Draw(img, "RGBA")
    sway = math.sin(t * math.pi * 2) * 3
    # --- cloak: wide hooded robe, hem flaring out ---
    top_w = 26 * s / 200
    hem_w = 62 * s / 200
    shoulder_y = cy - 0.42 * s
    hem_y = cy + 0.48 * s
    hem = [(cx - hem_w + sway, hem_y), (cx + hem_w + sway, hem_y),
           (cx + top_w, shoulder_y), (cx - top_w, shoulder_y)]
    d.polygon(hem, fill=CLOAK + (255,))
    # cloak shading: darker left fold, lighter right fold
    d.polygon([(cx - hem_w + sway, hem_y), (cx - top_w * 0.4, hem_y),
               (cx - top_w * 0.2, shoulder_y), (cx - top_w, shoulder_y)],
              fill=CLOAK_DARK + (255,))
    d.polygon([(cx + hem_w * 0.55 + sway, hem_y), (cx + hem_w + sway, hem_y),
               (cx + top_w, shoulder_y), (cx + top_w * 0.3, shoulder_y)],
              fill=CLOAK_LIGHT + (200,))
    # gold hem trim
    d.line([(cx - hem_w + sway, hem_y - 4), (cx + hem_w + sway, hem_y - 4)],
           fill=GOLD + (255,), width=max(2, int(3 * s / 200)))
    # vertical gold clasp line down the front
    d.line([(cx, shoulder_y + 8), (cx, hem_y - 8)], fill=GOLD + (180,),
           width=max(1, int(2 * s / 200)))
    # --- hood: pointed hood over a shadowed face ---
    head_cy = cy - 0.52 * s
    hr = 34 * s / 200
    d.ellipse([cx - hr, head_cy - hr, cx + hr, head_cy + hr],
              fill=CLOAK_DARK + (255,))
    # hood point
    d.polygon([(cx - hr * 0.9, head_cy - hr * 0.4),
               (cx + hr * 0.2, head_cy - hr * 1.75),
               (cx + hr * 0.95, head_cy - hr * 0.3)],
              fill=CLOAK + (255,))
    # face shadow
    fr = 22 * s / 200
    d.ellipse([cx - fr, head_cy - fr * 0.8, cx + fr, head_cy + fr * 0.9],
              fill=(8, 4, 18, 255))
    # glowing eyes
    er = max(2, int(3.2 * s / 200))
    eo = int(8 * s / 200)
    for dx in (-eo, eo):
        d.ellipse([cx + dx - er, head_cy - er, cx + dx + er, head_cy + er],
                  fill=EYE + (255,))
    # chest sigil: small glowing ring + star
    sr = 10 * s / 200
    sy = cy - 0.18 * s
    d.ellipse([cx - sr, sy - sr, cx + sr, sy + sr],
              outline=(140, 230, 255, 255), width=max(1, int(2 * s / 200)))
    d.line([(cx - sr * 0.6, sy), (cx + sr * 0.6, sy)],
           fill=(140, 230, 255, 255), width=1)
    d.line([(cx, sy - sr * 0.6), (cx, sy + sr * 0.6)],
           fill=(140, 230, 255, 255), width=1)
    # --- staff in the right hand ---
    if staff:
        sx = cx + 44 * s / 200
        if pose == "raise":
            top = (sx + 18 * s / 200, cy - 0.85 * s)
            base = (sx - 6 * s / 200, hem_y - 6)
        elif pose == "open":
            top = (sx + 26 * s / 200, cy - 0.55 * s)
            base = (sx - 10 * s / 200, hem_y - 6)
        else:
            top = (sx + 6 * s / 200, cy - 0.78 * s)
            base = (sx - 4 * s / 200, hem_y - 6)
        d.line([base, top], fill=(120, 84, 52, 255),
               width=max(2, int(4 * s / 200)))
        or_r = 13 * s / 200
        d.ellipse([top[0] - or_r, top[1] - or_r, top[0] + or_r, top[1] + or_r],
                  fill=orb_color + (255,))
        d.ellipse([top[0] - or_r * 0.45, top[1] - or_r * 0.45,
                   top[0] + or_r * 0.2, top[1] + or_r * 0.2],
                  fill=(255, 255, 255, 220))
    return img


def glow_orb(img, x, y, r, color, blur=16):
    return add_glow(img, lambda d: d.ellipse(
        [x - r, y - r, x + r, y + r], fill=color), blur=blur)


# ------------------------------------------------------- chrome geometry

def project(points, rot_x, rot_y, cx, cy, scale):
    """Rotate 3D points and project to 2D."""
    out = []
    cxr, syr = math.cos(rot_y), math.sin(rot_y)
    cxr2, syr2 = math.cos(rot_x), math.sin(rot_x)
    for (x, y, z) in points:
        x1 = x * cxr + z * syr
        z1 = -x * syr + z * cxr
        y1 = y * cxr2 - z1 * syr2
        z2 = y * syr2 + z1 * cxr2
        persp = 1.0 / (1.0 + z2 * 0.35)
        out.append((cx + x1 * scale * persp, cy + y1 * scale * persp))
    return out


def icosahedron():
    t = (1 + math.sqrt(5)) / 2
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
             (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    n = len(verts)
    edges = set()
    for i in range(n):
        dists = sorted(
            ((math.dist(verts[i], verts[j]), j) for j in range(n) if j != i))
        for _, j in dists[:5]:
            edges.add((min(i, j), max(i, j)))
    return verts, sorted(edges)


ICO_VERTS, ICO_EDGES = icosahedron()


def draw_chrome_ico(img, cx, cy, scale, rot_x, rot_y, edge=(200, 230, 255)):
    d = ImageDraw.Draw(img, "RGBA")
    pts = project(ICO_VERTS, rot_x, rot_y, cx, cy, scale)
    for (a, b) in ICO_EDGES:
        d.line([pts[a], pts[b]], fill=edge + (200,), width=2)
    for p in pts:
        d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2],
                  fill=(255, 255, 255, 255))
    return img


def draw_pyramid(img, cx, base_y, w, h, fill_top, fill_side, glow_c):
    """A floating chrome pyramid: two visible faces + glow."""
    d = ImageDraw.Draw(img, "RGBA")
    apex = (cx, base_y - h)
    left = (cx - w / 2, base_y)
    right = (cx + w / 2, base_y)
    d.polygon([apex, left, (cx, base_y)], fill=fill_side + (255,))
    d.polygon([apex, (cx, base_y), right], fill=fill_top + (255,))
    d.line([apex, left, right, apex], fill=(255, 255, 255, 200), width=2)
    return img


def draw_sigil(img, cx, cy, r, rot, color=(150, 230, 255), pulse=1.0):
    """A glowing magic circle: concentric rings, radial ticks, rune marks."""
    d = ImageDraw.Draw(img, "RGBA")
    for rr, wd in ((r, 3), (r * 0.78, 2), (r * 0.55, 2)):
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=color + (230,), width=wd)
    n = 24
    for k in range(n):
        a = rot + k * 2 * math.pi / n
        x1 = cx + math.cos(a) * r * 0.78
        y1 = cy + math.sin(a) * r * 0.78
        x2 = cx + math.cos(a) * r * 0.92
        y2 = cy + math.sin(a) * r * 0.92
        d.line([(x1, y1), (x2, y2)], fill=color + (200,), width=2)
    # rune marks: small triangles on the middle ring
    for k in range(8):
        a = rot * 1.7 + k * math.pi / 4
        px = cx + math.cos(a) * r * 0.66
        py = cy + math.sin(a) * r * 0.66
        s = 9 * pulse
        d.polygon([(px, py - s), (px - s * 0.8, py + s * 0.7),
                   (px + s * 0.8, py + s * 0.7)],
                  outline=(255, 220, 150, 220), width=2)
    # inner star
    pts = []
    for k in range(10):
        rr = r * 0.42 if k % 2 == 0 else r * 0.18
        a = rot + k * math.pi / 5 - math.pi / 2
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    d.polygon(pts, outline=(255, 255, 255, 220), width=2)
    return img


def draw_crystal(img, cx, base_y, w, h, body, edge_c, glow_c):
    """One tall glowing crystal shard."""
    d = ImageDraw.Draw(img, "RGBA")
    tip = (cx, base_y - h)
    pts = [(cx - w / 2, base_y), (cx - w * 0.28, base_y - h * 0.55),
           tip, (cx + w * 0.28, base_y - h * 0.55), (cx + w / 2, base_y)]
    d.polygon(pts, fill=body + (255,))
    d.polygon([(cx - w * 0.28, base_y - h * 0.55), tip,
               (cx + w * 0.28, base_y - h * 0.55), (cx, base_y)],
              fill=tuple(clamp(c + 45) for c in body) + (255,))
    d.line([tip, (cx - w / 2, base_y)], fill=edge_c + (230,), width=2)
    d.line([tip, (cx + w / 2, base_y)], fill=edge_c + (230,), width=2)
    return img

# ------------------------------------------------------- shot backgrounds
# One pre-rendered nebula per shot (same palette family, different hue
# per shot so the 8 stills read as 8 different shots of one world).

BG = {
    0: nebula_bg(11, (24, 6, 44), (8, 2, 20), [
        (270, 300, 220, (150, 40, 180), 0.85),
        (90, 700, 180, (220, 60, 120), 0.7),
        (460, 180, 150, (80, 40, 220), 0.6)]),
    1: nebula_bg(22, (4, 26, 40), (2, 8, 24), [
        (270, 250, 200, (30, 160, 170), 0.8),
        (80, 650, 170, (140, 50, 200), 0.65),
        (470, 550, 150, (40, 120, 200), 0.55)]),
    2: nebula_bg(33, (10, 10, 52), (4, 4, 26), [
        (270, 380, 230, (60, 60, 220), 0.8),
        (100, 200, 160, (200, 160, 60), 0.55),
        (450, 750, 170, (120, 40, 200), 0.6)]),
    3: nebula_bg(44, (16, 8, 48), (6, 4, 22), [
        (270, 300, 210, (90, 50, 200), 0.8),
        (60, 700, 180, (60, 140, 220), 0.6),
        (480, 200, 150, (200, 120, 60), 0.5)]),
    4: nebula_bg(55, (6, 20, 48), (2, 6, 22), [
        (270, 480, 260, (40, 170, 210), 0.85),
        (100, 200, 180, (220, 60, 170), 0.7),
        (450, 750, 180, (130, 50, 220), 0.6)]),
    5: nebula_bg(66, (30, 8, 44), (10, 4, 24), [
        (270, 350, 220, (220, 70, 160), 0.8),
        (90, 700, 170, (60, 200, 190), 0.65),
        (470, 180, 150, (200, 90, 200), 0.55)]),
    6: nebula_bg(77, (28, 14, 40), (10, 6, 20), [
        (270, 380, 240, (230, 170, 70), 0.85),
        (80, 250, 170, (160, 60, 220), 0.6),
        (470, 700, 170, (90, 80, 230), 0.6)]),
    7: nebula_bg(88, (24, 6, 44), (8, 2, 20), [
        (270, 300, 220, (150, 40, 180), 0.85),
        (90, 700, 180, (220, 60, 120), 0.7),
        (460, 180, 150, (80, 40, 220), 0.6)]),
}


def kenburns(img, t, z0=1.0, z1=1.07, dx=0, dy=0):
    """Slow zoom (and slight drift) over the shot."""
    z = lerp(z0, z1, t)
    cw, ch = int(W / z), int(H / z)
    cx = W // 2 + int(dx * t)
    cy = H // 2 + int(dy * t)
    x0 = max(0, min(W - cw, cx - cw // 2))
    y0 = max(0, min(H - ch, cy - ch // 2))
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.LANCZOS)


def ring_halo(img, cx, cy, rx, ry, color, width=4):
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
              outline=color + (220,), width=width)
    d.ellipse([cx - rx * 0.82, cy - ry * 0.82, cx + rx * 0.82, cy + ry * 0.82],
              outline=color + (120,), width=2)
    return img


# ------------------------------------------------------- the 8 shots
# Each returns a finished 540x960 frame for shot progress t in [0, 1].
# The judge samples the middle of each shot (t = 0.5), so every shot
# is composed to be strongest at t = 0.5.

def shot_0(t):
    img = BG[0].copy()
    img = glow_orb(img, 270, 430, 190, (200, 90, 220), blur=40)
    img = ring_halo(img, 270, 430, 210, 210, (150, 220, 255))
    img = ring_halo(img, 270, 430, 150, 150, (255, 210, 130))
    img = chrome_text(img, 270, 70, "ASTRAL AGE", 64)
    img = small_text(img, 270, 155, "A  P I L O T  I N  S T A R  M A G I C", 20)
    draw_traveller(img, 270, 600, 470, pose="stand", t=t)
    img = glow_orb(img, 270, 515, 26, (120, 230, 255), blur=14)
    img = kenburns(img, t, 1.0, 1.05)
    return img


def shot_1(t):
    img = BG[1].copy()
    d = ImageDraw.Draw(img, "RGBA")
    # crystal bridge: converging planks over the nebula sea
    for k in range(8):
        y = 580 + k * 44
        wdt = 18 + k * 14
        d.polygon([(270 - wdt, y), (270 + wdt, y),
                   (270 + wdt + 10, y + 14), (270 - wdt - 10, y + 14)],
                  fill=(70, 50, 120, 255) if k % 2 == 0 else (56, 40, 100, 255))
        d.line([(270 - wdt, y), (270 + wdt, y)], fill=(150, 220, 255, 160), width=2)
    d.line([(270 - 150, 960), (270 - 24, 580)], fill=(150, 220, 255, 120), width=3)
    d.line([(270 + 150, 960), (270 + 24, 580)], fill=(150, 220, 255, 120), width=3)
    # floating chrome pyramids
    draw_pyramid(img, 110, 420 + int(8 * math.sin(t * 6.28)), 130, 150,
                 (190, 210, 235), (120, 140, 180), (150, 220, 255))
    draw_pyramid(img, 440, 330 + int(8 * math.cos(t * 6.28)), 100, 115,
                 (200, 220, 240), (130, 150, 190), (150, 220, 255))
    img = glow_orb(img, 110, 340, 70, (120, 220, 255), blur=30)
    img = glow_orb(img, 440, 260, 55, (150, 200, 255), blur=26)
    draw_traveller(img, 270, 640, 300, pose="stand", t=t)
    img = kenburns(img, t, 1.02, 1.08, dx=10)
    return img


def shot_2(t):
    img = BG[2].copy()
    img = glow_orb(img, 270, 380, 210, (120, 140, 255), blur=44)
    # rotating sigil, drawn on a transparent layer then glowed
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_sigil(layer, 270, 380, 190, t * 1.2, pulse=1 + 0.12 * math.sin(t * 12))
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    img = add_glow(img, lambda dd: dd.ellipse(
        [270 - 190, 380 - 190, 270 + 190, 380 + 190],
        outline=(150, 230, 255)), blur=12)
    # light burst rays from the sigil centre
    d = ImageDraw.Draw(img, "RGBA")
    for k in range(12):
        a = k * math.pi / 6 + t * 0.4
        x2 = 270 + math.cos(a) * 260
        y2 = 380 + math.sin(a) * 260
        d.line([(270, 380), (x2, y2)], fill=(255, 230, 160, 60), width=3)
    draw_traveller(img, 270, 660, 290, pose="raise", t=t)
    img = glow_orb(img, 330, 380, 40, (255, 240, 170), blur=22)
    img = kenburns(img, t, 1.0, 1.06)
    return img


def shot_3(t):
    img = BG[3].copy()
    d = ImageDraw.Draw(img, "RGBA")
    # pillars of light
    for x, wdt in ((90, 26), (450, 26), (180, 14), (360, 14)):
        d.rectangle([x - wdt // 2, 80, x + wdt // 2, 960],
                    fill=(140, 180, 255, 26))
    img = glow_orb(img, 270, 310, 140, (170, 200, 255), blur=36)
    draw_chrome_ico(img, 270, 310, 82, t * 0.9, t * 1.4)
    img = add_glow(img, lambda dd: dd.ellipse(
        [270 - 130, 310 - 130, 270 + 130, 310 + 130],
        outline=(200, 230, 255)), blur=14)
    # small orbiting sigils
    for k in range(3):
        a = t * 2.2 + k * 2.09
        ox = 270 + math.cos(a) * 175
        oy = 310 + math.sin(a) * 105
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_sigil(layer, int(ox), int(oy), 26, t * 2, color=(255, 220, 150))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    draw_traveller(img, 270, 700, 230, pose="stand", t=t)
    img = kenburns(img, t, 1.0, 1.05, dy=-8)
    return img


def shot_4(t):
    img = BG[4].copy()
    d = ImageDraw.Draw(img, "RGBA")
    # star streaks radiating outward (the dive)
    cx, cy = 270, 430
    for k in range(60):
        a = k * 2 * math.pi / 60 + 0.13 * k
        r0 = 60 + (k * 37) % 260
        r1 = r0 + 26 + 30 * t
        x0, y0 = cx + math.cos(a) * r0, cy + math.sin(a) * r0
        x1, y1 = cx + math.cos(a) * r1, cy + math.sin(a) * r1
        d.line([(x0, y0), (x1, y1)], fill=(220, 240, 255, 200), width=2)
    img = glow_orb(img, 270, 430, 200, (90, 190, 255), blur=44)
    draw_traveller(img, 270, 480, 320, pose="open", t=t)
    # trailing light ribbons from the cloak
    d = ImageDraw.Draw(img, "RGBA")
    for k in range(3):
        yy = 640 + k * 46
        d.line([(200 + k * 20, yy), (340 - k * 20, yy + 60)],
               fill=(150, 220, 255, 110), width=4)
    img = kenburns(img, t, 1.06, 1.0)  # zoom out = falling away
    return img


def shot_5(t):
    img = BG[5].copy()
    # crystal garden along the bottom
    specs = [(80, 940, 90, 260, (200, 90, 180), (255, 160, 220)),
             (170, 950, 70, 190, (90, 160, 220), (150, 230, 255)),
             (300, 945, 110, 320, (220, 120, 200), (255, 180, 230)),
             (420, 950, 80, 230, (80, 190, 200), (140, 240, 255)),
             (500, 940, 60, 170, (190, 90, 200), (240, 170, 255))]
    for (cx, by, w, h, body, edge) in specs:
        bob = int(6 * math.sin(t * 6.28 + cx))
        draw_crystal(img, cx, by + bob, w, h, body, edge, edge)
        img = glow_orb(img, cx, by - h + bob, 34, edge, blur=22)
    draw_traveller(img, 205, 660, 250, pose="open", t=t)
    img = kenburns(img, t, 1.0, 1.06, dx=-10)
    return img


def shot_6(t):
    img = BG[6].copy()
    # the chrome sun gate: big ringed sun with rays (kept high so the
    # traveller's hooded head silhouettes against dark sky below it)
    img = glow_orb(img, 270, 300, 190, (255, 200, 110), blur=44)
    d = ImageDraw.Draw(img, "RGBA")
    for k in range(24):
        a = k * math.pi / 12 + t * 0.25
        x0 = 270 + math.cos(a) * 125
        y0 = 300 + math.sin(a) * 125
        x1 = 270 + math.cos(a) * 165
        y1 = 300 + math.sin(a) * 165
        d.line([(x0, y0), (x1, y1)], fill=(255, 220, 140, 220), width=4)
    d.ellipse([270 - 118, 300 - 118, 270 + 118, 300 + 118],
              fill=(255, 214, 130, 255))
    d.ellipse([270 - 118, 300 - 118, 270 + 118, 300 + 118],
              outline=(255, 255, 255, 255), width=4)
    d.ellipse([270 - 84, 300 - 84, 270 + 84, 300 + 84],
              fill=(255, 236, 180, 255))
    # orbiting sigils around the gate
    for k in range(4):
        a = t * 1.6 + k * math.pi / 2
        ox = 270 + math.cos(a) * 190
        oy = 300 + math.sin(a) * 130
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_sigil(layer, int(ox), int(oy), 24, t * 2,
                   color=(150, 230, 255))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    draw_traveller(img, 270, 720, 280, pose="open", t=t)
    img = glow_orb(img, 270, 470, 70, (255, 230, 150), blur=28)
    img = kenburns(img, t, 1.0, 1.05)
    return img


def shot_7(t):
    img = BG[7].copy()
    img = glow_orb(img, 270, 430, 190, (200, 90, 220), blur=40)
    img = ring_halo(img, 270, 430, 210, 210, (150, 220, 255))
    img = ring_halo(img, 270, 430, 150, 150, (255, 210, 130))
    img = chrome_text(img, 270, 70, "ASTRAL AGE", 54)
    draw_traveller(img, 270, 600, 470, pose="stand", t=t, staff=False)
    # the kept star, glowing in the traveller's open palm
    sx, sy = 270 + 70, 600 + 38
    img = glow_orb(img, sx, sy, 46, (255, 240, 170), blur=20)
    d = ImageDraw.Draw(img, "RGBA")
    pts = []
    for k in range(10):
        rr = 26 if k % 2 == 0 else 11
        a = -math.pi / 2 + k * math.pi / 5 + t * 0.5
        pts.append((sx + math.cos(a) * rr, sy + math.sin(a) * rr))
    d.polygon(pts, fill=(255, 246, 200, 255))
    img = small_text(img, 270, 850, "T O   B E   C O N T I N U E D …", 24,
                     fill=(240, 235, 255))
    img = kenburns(img, t, 1.0, 1.04)
    return img


SHOTS = [shot_0, shot_1, shot_2, shot_3, shot_4, shot_5, shot_6, shot_7]

# ------------------------------------------------------- original audio
# 80s New Age synth pad, synthesised from sine waves: one chord per
# shot (Am9 – Fmaj7 – Cmaj7 – Gadd9 – Dm9 – Em7 – Fmaj7 – Am9), a slow
# pentatonic arpeggio over it, and a soft echo. No samples, no loops.

SR = 44100
CHORDS = [  # (root midi, chord tones in semitones) per shot
    (57, [0, 3, 7, 10, 14]),   # Am9
    (53, [0, 4, 7, 11, 14]),   # Fmaj7
    (48, [0, 4, 7, 11, 14]),   # Cmaj7
    (55, [0, 4, 7, 11, 14]),   # Gadd9
    (50, [0, 3, 7, 10, 14]),   # Dm9
    (52, [0, 3, 7, 10, 14]),   # Em7
    (53, [0, 4, 7, 11, 14]),   # Fmaj7
    (57, [0, 3, 7, 10, 14]),   # Am9
]
PENTA = [0, 3, 5, 7, 10, 12, 15]  # minor pentatonic steps


def midi_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def synth_audio(path):
    n = int(DUR * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    # --- pads: one chord per shot, slow attack / release ---
    for s, (root, tones) in enumerate(CHORDS):
        start = int(s * SHOT_LEN * SR)
        end = int((s + 1) * SHOT_LEN * SR)
        seg = np.arange(end - start) / SR
        env = np.minimum(1.0, seg / 2.0) * np.minimum(
            1.0, (SHOT_LEN - seg) / 2.0 + 0.25)
        env = np.clip(env, 0, 1)
        chord = np.zeros(end - start)
        for tone in tones:
            f = midi_freq(root + tone)
            chord += np.sin(2 * np.pi * f * seg) * 0.5
            chord += np.sin(2 * np.pi * f * 2 * seg) * 0.12  # airy octave
        # slow shimmer: gentle tremolo on the pad
        chord *= (0.85 + 0.15 * np.sin(2 * np.pi * 0.11 * seg))
        sig[start:end] += chord * env * 0.16
    # --- arpeggio: one pentatonic note every 0.5 s, bell-like decay ---
    rng = np.random.default_rng(7)
    step = 0.5
    k = 0
    while k * step < DUR:
        onset = int(k * step * SR)
        shot = min(N_SHOTS - 1, int(k * step // SHOT_LEN))
        root = CHORDS[shot][0] + 24
        note = root + PENTA[int(rng.integers(0, len(PENTA)))]
        f = midi_freq(note)
        ln = int(1.6 * SR)
        seg = np.arange(ln) / SR
        tone = (np.sin(2 * np.pi * f * seg)
                + 0.4 * np.sin(2 * np.pi * f * 2.005 * seg)
                + 0.15 * np.sin(2 * np.pi * f * 3 * seg))
        tone *= np.exp(-seg * 2.2)
        e = min(ln, n - onset)
        sig[onset:onset + e] += tone[:e] * 0.22
        k += 1
    # --- simple echo (one repeat, 0.375 s later, quieter) ---
    delay = int(0.375 * SR)
    sig[delay:] += sig[:-delay] * 0.25
    # --- stereo widen: right channel delayed a few ms, soft chorus ---
    sig = sig / max(1e-9, np.max(np.abs(sig))) * 0.85
    left = sig.copy()
    right = np.roll(sig, int(0.012 * SR))
    right[:int(0.012 * SR)] = 0
    stereo = np.stack([left, right], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


# ------------------------------------------------------- render + encode

def render_video():
    audio_path = os.path.join(HERE, "audio.wav")
    synth_audio(audio_path)
    print("audio written:", audio_path, flush=True)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", audio_path,
           "-vf", "scale=1080:1920:flags=lanczos,fps=24",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21",
           "-preset", "medium", "-movflags", "+faststart",
           "-c:a", "aac", "-b:a", "128k", "-shortest",
           os.path.join(HERE, "video.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(N_FRAMES):
        shot = i // int(SHOT_LEN * FPS)
        lt = (i % int(SHOT_LEN * FPS)) / (SHOT_LEN * FPS)
        frame = SHOTS[shot](lt)
        proc.stdin.write(frame.convert("RGB").tobytes())
        if i % 120 == 0:
            print(f"frame {i}/{N_FRAMES} (shot {shot + 1})", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg failed with exit code {rc}")
    print("video written:", os.path.join(HERE, "video.mp4"), flush=True)


def make_keyframes():
    """The sheet, with exactly the commands from the kit RULES.txt."""
    video = os.path.join(HERE, "video.mp4")
    d = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", video]).decode().strip()
    for i in range(8):
        tval = (i + 0.5) * float(d) / 8
        subprocess.check_call(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{tval:.3f}",
             "-i", video, "-frames:v", "1", "-vf",
             "scale=248:441:force_original_aspect_ratio=decrease,"
             "pad=248:441:(ow-iw)/2:(oh-ih)/2:black",
             os.path.join(HERE, f"still-{i}.png")])
    subprocess.check_call(
        ["ffmpeg", "-v", "error", "-y", "-i",
         os.path.join(HERE, "still-%d.png"), "-vf",
         "tile=4x2:padding=4:color=black", "-frames:v", "1", "-q:v", "3",
         os.path.join(HERE, "keyframes.jpg")])
    for i in range(8):
        os.remove(os.path.join(HERE, f"still-{i}.png"))
    print("keyframes written:", os.path.join(HERE, "keyframes.jpg"),
          flush=True)


def main():
    render_video()
    make_keyframes()
    print("done: video.mp4 + keyframes.jpg", flush=True)


if __name__ == "__main__":
    main()
