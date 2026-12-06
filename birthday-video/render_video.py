"""Render the 20 s birthday video (1080x1920, 30 fps) from the four family photos.

Usage:
  python3 render_video.py preview 1.5 4.0 ...   # write PNG stills for the given times
  python3 render_video.py render out.mp4 music.wav
"""
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
UP = "/root/.claude/uploads/b1d96e93-5294-5be0-9a1a-cf92aa3a152e"
PHOTOS = {
    "dad": f"{UP}/fadbc533-image.jpg",
    "mom": f"{UP}/84a0ae29-image.jpg",
    "couple": f"{UP}/006ff948-image.jpg",
    "family": f"{UP}/864abfbd-image.jpg",
}
FONT = lambda n: os.path.join(HERE, "fonts", n)  # noqa: E731
EMOJI_FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"

W, H, FPS, DUR = 1080, 1920, 30, 20.0
NFRAMES = int(FPS * DUR)

# beat grid shared with make_music.py: beat n at T0 + n*BEAT
T0, BEAT = 1.0, 0.7
CUTS = [0.0, 3.1, 6.6, 9.4, 12.2, 15.7, DUR]   # beats 3, 8, 12, 16, 21
DAD_POP = T0 + 22 * BEAT                         # final "you" = 16.4 s

GOLD_L = np.array([255, 238, 190])
GOLD_M = np.array([236, 196, 120])
GOLD_D = np.array([176, 122, 48])
CREAM = (255, 244, 228)
CONFETTI = [(240, 198, 104), (255, 226, 150), (222, 60, 128), (246, 140, 172),
            (255, 246, 230), (80, 182, 176), (190, 40, 70)]


# --------------------------------------------------------------- helpers ---
def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def out_cubic(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def out_back(x, s=1.7):
    x = clamp01(x)
    return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


def font(name, size, weight=None):
    f = ImageFont.truetype(FONT(name), size)
    if weight is not None:
        f.set_variation_by_axes([weight])
    return f


def with_opacity(img, op):
    if op >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * op)))
    return out


def scaled(img, s):
    if abs(s - 1) < 1e-3:
        return img
    w, h = img.size
    return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)


def paste(base, spr, cx, cy, op=1.0, scale=1.0):
    """Alpha-composite sprite centred at (cx, cy) with clipping."""
    if op <= 0.003:
        return
    spr = with_opacity(scaled(spr, scale), op)
    w, h = spr.size
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(w, W - x0), min(h, H - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if (sx0, sy0, sx1, sy1) != (0, 0, w, h):
        spr = spr.crop((sx0, sy0, sx1, sy1))
    base.alpha_composite(spr, (x0 + sx0, y0 + sy0))


def text_mask(text, fnt, tracking=0):
    pad = int(fnt.size * 0.6)
    if tracking == 0:
        bb = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=fnt)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        m = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
        ImageDraw.Draw(m).text((pad - bb[0], pad - bb[1]), text, font=fnt, fill=255)
        return m
    widths = [fnt.getlength(c) for c in text]
    total = sum(widths) + tracking * (len(text) - 1)
    asc, desc = fnt.getmetrics()
    m = Image.new("L", (int(total) + 2 * pad, asc + desc + 2 * pad), 0)
    d = ImageDraw.Draw(m)
    x = pad
    for c, cw in zip(text, widths):
        d.text((x, pad), c, font=fnt, fill=255)
        x += cw + tracking
    return m.crop(m.getbbox()).crop((-pad, -pad, m.getbbox()[2] - m.getbbox()[0] + pad,
                                     m.getbbox()[3] - m.getbbox()[1] + pad))


def colorize(mask, kind):
    w, h = mask.size
    a = np.asarray(mask, dtype=np.float32) / 255.0
    if kind == "gold":
        bb = mask.getbbox() or (0, 0, w, h)
        y = (np.arange(h, dtype=np.float32) - bb[1]) / max(1, bb[3] - bb[1])
        y = np.clip(y, 0, 1)[:, None]
        # light -> mid -> dark with a soft highlight band near the top third
        c = np.where(y < 0.45,
                     GOLD_L + (GOLD_M - GOLD_L) * (y / 0.45),
                     GOLD_M + (GOLD_D - GOLD_M) * ((y - 0.45) / 0.55))
        c = c[:, :, None] if c.ndim == 2 else c
        rgb = np.broadcast_to(c.reshape(h, 1, 3), (h, w, 3))
    else:
        rgb = np.broadcast_to(np.array(kind, dtype=np.float32), (h, w, 3))
    out = np.dstack([rgb, a[:, :, None] * 255]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def styled_text(text, fnt, kind="gold", tracking=0, glow=0.0, shadow=0.55):
    m = text_mask(text, fnt, tracking)
    w, h = m.size
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if glow > 0:
        g = m.filter(ImageFilter.GaussianBlur(fnt.size * 0.16))
        out.alpha_composite(colorize(g.point(lambda v: int(v * glow)), (255, 205, 120)))
    if shadow > 0:
        s = m.filter(ImageFilter.GaussianBlur(max(2, fnt.size * 0.05)))
        s = s.point(lambda v: int(v * shadow))
        sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sh.alpha_composite(colorize(s, (25, 4, 12)), (0, max(2, fnt.size // 22)))
        out.alpha_composite(sh)
    out.alpha_composite(colorize(m, kind))
    return out


def wrap(text, fnt, maxw):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if fnt.getlength(t) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    return lines


# ---------------------------------------------------------------- assets ---
def load_photo(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def build_background():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.45) / (H * 0.62)) ** 2)
    d = np.clip(d, 0, 1.4) / 1.4
    c0 = np.array([92, 22, 50], np.float32)    # warm plum-maroon centre
    c1 = np.array([16, 4, 12], np.float32)     # near-black edge
    t = (d ** 1.4)[:, :, None]
    img = c0 * (1 - t) + c1 * t
    # faint diagonal warm wash
    img += (np.clip(1 - yy / H, 0, 1) * 10)[:, :, None] * np.array([1.0, 0.5, 0.2])
    noise = np.random.default_rng(3).normal(0, 1.6, img.shape[:2])[:, :, None]
    return Image.fromarray(np.clip(img + noise, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def bokeh_sprite(r, color=(255, 214, 140)):
    s = int(r * 3.2)
    im = Image.new("RGBA", (s, s), color + (0,))
    m = Image.new("L", (s, s), 0)
    ImageDraw.Draw(m).ellipse((s / 2 - r, s / 2 - r, s / 2 + r, s / 2 + r), fill=255)
    m = m.filter(ImageFilter.GaussianBlur(r * 0.35))
    im.putalpha(m)
    return im


def sparkle_sprite(size=90):
    s = size
    m = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(m)
    c = s / 2
    d.polygon([(c, 0), (c + s * 0.06, c), (c, s), (c - s * 0.06, c)], fill=255)
    d.polygon([(0, c), (c, c - s * 0.06), (s, c), (c, c + s * 0.06)], fill=255)
    core = Image.new("L", (s, s), 0)
    ImageDraw.Draw(core).ellipse((c - s * 0.12, c - s * 0.12, c + s * 0.12, c + s * 0.12), fill=255)
    m = Image.composite(Image.new("L", (s, s), 255), m, core.filter(ImageFilter.GaussianBlur(s * 0.06)))
    glow = m.filter(ImageFilter.GaussianBlur(s * 0.08))
    m = Image.fromarray(np.maximum(np.asarray(m), (np.asarray(glow) * 0.8).astype(np.uint8)))
    im = Image.new("RGBA", (s, s), (255, 236, 190, 0))
    im.putalpha(m)
    return im


CW, CH = 880, 1173          # photo inside the card (3:4)
CARD_CY = 270 + CH // 2      # card centre y
CARD_M = 70                  # margin for shadow / border
BORDER = 7
RADIUS = 30


def build_card_base():
    w, h = CW + 2 * CARD_M, CH + 2 * CARD_M
    base = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh = Image.new("L", (w, h), 0)
    ImageDraw.Draw(sh).rounded_rectangle(
        (CARD_M - 4, CARD_M + 18, CARD_M + CW + 4, CARD_M + CH + 26), RADIUS + 8, fill=170)
    sh = sh.filter(ImageFilter.GaussianBlur(26))
    base.alpha_composite(colorize(sh, (8, 0, 4)))
    # gold frame with gradient
    fm = Image.new("L", (w, h), 0)
    ImageDraw.Draw(fm).rounded_rectangle(
        (CARD_M - BORDER, CARD_M - BORDER, CARD_M + CW + BORDER, CARD_M + CH + BORDER),
        RADIUS + BORDER, fill=255)
    base.alpha_composite(colorize(fm, "gold"))
    mask = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, CW - 1, CH - 1), RADIUS, fill=255)
    return base, mask


def make_polaroid(photo, pw=330, rot=0.0, crop=None):
    ph = int(pw * 4 / 3)
    if crop is not None:  # normalised (x0, y0, x1, y1)
        iw, ih = photo.size
        photo = photo.crop((int(crop[0] * iw), int(crop[1] * ih), int(crop[2] * iw), int(crop[3] * ih)))
    side, bottom = 18, 64
    cw, ch = pw + 2 * side, ph + side + bottom
    M = 50
    im = Image.new("RGBA", (cw + 2 * M, ch + 2 * M), (0, 0, 0, 0))
    sh = Image.new("L", im.size, 0)
    ImageDraw.Draw(sh).rectangle((M + 6, M + 14, M + cw + 6, M + ch + 14), fill=150)
    im.alpha_composite(colorize(sh.filter(ImageFilter.GaussianBlur(16)), (8, 0, 4)))
    card = Image.new("RGBA", (cw, ch), (255, 251, 243, 255))
    card.paste(ImageOps.fit(photo, (pw, ph), Image.LANCZOS, centering=(0.5, 0.4)), (side, side))
    im.alpha_composite(card, (M, M))
    return im.rotate(rot, Image.BICUBIC, expand=True)


class Assets:
    pass


A = Assets()


def build_assets():
    A.bg = build_background()
    rng = np.random.default_rng(11)
    A.bokeh_sprites = [bokeh_sprite(r) for r in (10, 16, 24, 34, 48)]
    A.bokeh = [dict(x=rng.uniform(0, W), y=rng.uniform(0, H + 200), v=rng.uniform(18, 55),
                    sway=rng.uniform(10, 35), per=rng.uniform(3, 7), ph=rng.uniform(0, 6.28),
                    a=rng.uniform(0.10, 0.32), k=int(rng.integers(0, 5)))
               for _ in range(30)]
    A.sparkle = sparkle_sprite(96)

    A.photos = {k: load_photo(p) for k, p in PHOTOS.items()}
    # pre-scale sources for Ken Burns (slightly larger than card for crisp zoom)
    A.kb_src = {k: ImageOps.fit(v, (int(CW * 1.3), int(CH * 1.3)), Image.LANCZOS)
                for k, v in A.photos.items()}
    A.card_base, A.card_mask = build_card_base()

    lab = font("Montserrat.ttf", 36, 600)
    cap = font("PlayfairDisplay-Italic.ttf", 62, 500)
    A.scenes = []
    specs = [
        ("dad", "MEET THE LEGEND", "Master of the sofa,\nkeeper of the calm", (0.58, 0.47), 1.13),
        ("mom", "HIS PARTNER IN EVERYTHING", "(and the real boss of the house)", (0.60, 0.44), 1.12),
        ("couple", "TOGETHER", "they built a home full of love", (0.47, 0.36), 1.12),
        ("family", "AND RAISED TWO KIDS", "who are so proud to call you Dad", (0.55, 0.38), 1.07),
    ]
    for key, label, caption, focus, zoom in specs:
        lines = caption.split("\n") if "\n" in caption else wrap(caption, cap, 900)
        A.scenes.append(dict(
            key=key, focus=focus, zoom=zoom,
            label=styled_text(label, lab, "gold", tracking=9, shadow=0.6),
            caption=[styled_text(l, cap, CREAM, shadow=0.7) for l in lines],
        ))

    # opening
    A.once = styled_text("ONCE UPON A TIME…", font("Montserrat.ttf", 42, 500), "gold", tracking=12)
    A.line1 = styled_text("there was a man", font("GreatVibes-Regular.ttf", 150), "gold", glow=0.45)
    A.line2 = styled_text("we call Dad", font("GreatVibes-Regular.ttf", 172), "gold", glow=0.55)

    # finale
    A.hb = styled_text("Happy Birthday,", font("GreatVibes-Regular.ttf", 158), "gold", glow=0.5)
    A.dad = styled_text("Dad!", font("GreatVibes-Regular.ttf", 270), "gold", glow=0.7)
    A.love = styled_text("WITH ALL OUR LOVE", font("Montserrat.ttf", 36, 600), CREAM, tracking=10)
    A.kids = styled_text("— your kids —", font("PlayfairDisplay-Italic.ttf", 56, 500), "gold")
    ef = ImageFont.truetype(EMOJI_FONT, 109)
    em = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    ImageDraw.Draw(em).text((80, 80), "\U0001F382", font=ef, embedded_color=True, anchor="mm")
    A.cake = em.crop(em.getbbox()).resize((112, 112), Image.LANCZOS)

    # polaroids for the finale: (photo, centre x, centre y, rotation)
    A.pol = []
    # back row (faces in the upper part of the card), then front row on top
    for key, x, y, r, crop in [
            ("dad", 285, 430, 7, (0.34, 0.22, 0.97, 0.86)),
            ("mom", 795, 430, -7, (0.22, 0.18, 0.85, 0.82)),
            ("couple", 345, 715, -5, None),
            ("family", 735, 720, 5, None)]:
        A.pol.append(dict(img=make_polaroid(A.photos[key], 300, r, crop), x=x, y=y))

    A.confetti = simulate_confetti()


# -------------------------------------------------------------- confetti ---
def simulate_confetti():
    rng = np.random.default_rng(21)
    n_burst, n_rain = 210, 80
    n = n_burst + n_rain
    t_spawn = np.empty(n)
    x = np.empty(n)
    y = np.empty(n)
    vx = np.empty(n)
    vy = np.empty(n)
    half = n_burst // 2
    # two cannons in the bottom corners, firing up and inward
    for i in range(n_burst):
        left = i < half
        ang = math.radians(rng.uniform(50, 85))
        v = rng.uniform(3600, 6400)
        x[i] = -10 if left else W + 10
        y[i] = 1760
        vx[i] = (1 if left else -1) * v * math.cos(ang)
        vy[i] = -v * math.sin(ang)
        t_spawn[i] = DAD_POP + rng.uniform(0, 0.06)
    for i in range(n_burst, n):
        x[i] = rng.uniform(0, W)
        y[i] = -30
        vx[i] = rng.uniform(-40, 40)
        vy[i] = rng.uniform(150, 320)
        t_spawn[i] = rng.uniform(DAD_POP + 0.5, DUR - 0.8)
    props = dict(
        w=rng.uniform(13, 24, n), h=rng.uniform(7, 12, n),
        rot0=rng.uniform(0, 6.28, n), rotv=rng.uniform(-9, 9, n),
        flip0=rng.uniform(0, 6.28, n), flipv=rng.uniform(5, 14, n),
        swayA=rng.uniform(20, 70, n), swayF=rng.uniform(0.8, 2.0, n),
        col=rng.integers(0, len(CONFETTI), n),
    )
    # integrate
    dt = 1 / 240
    k, g = 4.2, 1450.0
    frames = {}
    t = DAD_POP - 0.01
    px, py, pvx, pvy = x.copy(), y.copy(), vx.copy(), vy.copy()
    alive_from = t_spawn
    next_frame = int(math.ceil(t * FPS))
    while next_frame < NFRAMES:
        ft = next_frame / FPS
        while t < ft:
            act = alive_from <= t
            pvy[act] += g * dt
            pvx[act] *= (1 - k * dt)
            pvy[act] *= (1 - k * dt)
            px[act] += pvx[act] * dt
            py[act] += pvy[act] * dt
            t += dt
        frames[next_frame] = (px.copy(), py.copy(), alive_from <= ft)
        next_frame += 1
    return dict(frames=frames, props=props, spawn=t_spawn)


def draw_confetti(base, fi, t):
    c = A.confetti
    if fi not in c["frames"]:
        return
    px, py, alive = c["frames"][fi]
    p = c["props"]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in np.nonzero(alive)[0]:
        age = t - c["spawn"][i]
        x = px[i] + p["swayA"][i] * math.sin(p["swayF"][i] * 6.28 * age) * min(1, age * 1.5)
        y = py[i]
        if y < -40 or y > H + 40 or x < -40 or x > W + 40:
            continue
        ang = p["rot0"][i] + p["rotv"][i] * age
        flip = math.cos(p["flip0"][i] + p["flipv"][i] * age)
        hw, hh = p["w"][i] / 2, p["h"][i] / 2 * max(0.15, abs(flip))
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(x + ca * dx - sa * dy, y + sa * dx + ca * dy)
               for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
        r, g_, b = CONFETTI[p["col"][i]]
        shade = 0.72 + 0.28 * abs(flip)
        d.polygon(pts, fill=(int(r * shade), int(g_ * shade), int(b * shade), 245))
    base.alpha_composite(layer)


# ----------------------------------------------------------------- scenes ---
def scene_opacity(i, t):
    a, b = CUTS[i], CUTS[i + 1]
    # outgoing clears quickly while the incoming scene builds: less double exposure
    op_in = smooth(t / 0.5) if i == 0 else smooth((t - (a - 0.12)) / 0.55)
    op_out = 1.0 if i == len(CUTS) - 2 else 1 - smooth((t - (b - 0.32)) / 0.36)
    return op_in * op_out, op_in, op_out


def draw_bokeh(base, t):
    for b in A.bokeh:
        y = (b["y"] - b["v"] * t) % (H + 200) - 100
        x = b["x"] + b["sway"] * math.sin(6.283 * t / b["per"] + b["ph"])
        a = b["a"] * (0.75 + 0.25 * math.sin(t * 1.3 + b["ph"] * 2))
        paste(base, A.bokeh_sprites[b["k"]], x, y, a)


def draw_sparkles(base, t, t_start, pts, seed):
    rng = np.random.default_rng(seed)
    for (x, y) in pts:
        ph = rng.uniform(0, 6.28)
        sp = rng.uniform(2.5, 4.5)
        sz = rng.uniform(0.35, 0.75)
        tw = 0.5 + 0.5 * math.sin(sp * (t - t_start) + ph)
        appear = smooth((t - t_start - rng.uniform(0, 0.4)) / 0.3)
        paste(base, A.sparkle, x, y, appear * tw, scale=sz * (0.6 + 0.4 * tw))


def draw_opening(base, t, op):
    p = smooth((t - 0.15) / 0.5)
    paste(base, A.once, W / 2, 720 + 18 * (1 - p), op * p)
    # ornament line drawing outwards from the centre
    q = out_cubic((t - 0.35) / 0.8)
    if q > 0:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        half = 270 * q
        y = 795
        d.line((W / 2 - half, y, W / 2 - 22, y), fill=(232, 192, 118, int(230 * op)), width=3)
        d.line((W / 2 + 22, y, W / 2 + half, y), fill=(232, 192, 118, int(230 * op)), width=3)
        s = 11 * q
        d.polygon([(W / 2, y - s), (W / 2 + s, y), (W / 2, y + s), (W / 2 - s, y)],
                  fill=(250, 220, 150, int(255 * op)))
        base.alpha_composite(layer)
    p1 = out_cubic((t - 0.8) / 0.6)
    paste(base, A.line1, W / 2, 935 + 24 * (1 - p1), op * smooth((t - 0.8) / 0.5),
          scale=0.96 + 0.04 * p1)
    p2 = out_cubic((t - 1.3) / 0.7)
    paste(base, A.line2, W / 2, 1120 + 24 * (1 - p2), op * smooth((t - 1.3) / 0.55),
          scale=0.95 + 0.05 * p2)
    draw_sparkles(base, t, 1.2, [(250, 900), (845, 1000), (300, 1230), (800, 1215), (560, 640)], 5)


def draw_photo_scene(base, s, t, i):
    a, b = CUTS[i], CUTS[i + 1]
    op, op_in, op_out = scene_opacity(i, t)
    if op <= 0.003:
        return
    tl = t - a
    # Ken Burns
    kb = clamp01((t - (a - 0.25)) / (b - a + 0.5))
    kb = smooth(kb) * 0.35 + kb * 0.65
    z = 1 + (s["zoom"] - 1) * kb
    src = A.kb_src[s["key"]]
    sw, sh = src.size
    vw, vh = sw / (z * 1.3), sh / (z * 1.3) * 1.0
    # window is CW/CH-shaped region of the oversize source
    fx, fy = s["focus"]
    cx = sw * (0.5 + (fx - 0.5) * kb)
    cy = sh * (0.5 + (fy - 0.5) * kb)
    cx = min(max(cx, vw / 2), sw - vw / 2)
    cy = min(max(cy, vh / 2), sh - vh / 2)
    box = (cx - vw / 2, cy - vh / 2, cx + vw / 2, cy + vh / 2)
    frame = src.resize((CW, CH), Image.BICUBIC, box=box)
    card = A.card_base.copy()
    card.paste(frame, (CARD_M, CARD_M), A.card_mask)
    pin = out_cubic((t - (a - 0.25)) / 0.75)
    scale = (0.93 + 0.07 * pin) * (1 + 0.035 * (1 - op_out))
    paste(base, card, W / 2, CARD_CY + 36 * (1 - pin), op, scale=scale)
    # text
    pl = out_cubic((tl - 0.1) / 0.5)
    paste(base, s["label"], W / 2, 190 + 18 * (1 - pl), op * smooth((tl - 0.1) / 0.4))
    n = len(s["caption"])
    y0 = 1555 - (n - 1) * 40
    for j, spr in enumerate(s["caption"]):
        st = 0.38 + 0.12 * j
        pc = out_cubic((tl - st) / 0.55)
        paste(base, spr, W / 2, y0 + 80 * j + 22 * (1 - pc), op * smooth((tl - st) / 0.45))


def draw_finale_back(base, t):
    a = CUTS[5]
    op, op_in, _ = scene_opacity(5, t)
    tl = t - a
    for k, pol in enumerate(A.pol):
        st = -0.1 + 0.13 * k
        p = (tl - st) / 0.55
        if p <= 0:
            continue
        e = out_back(p, 1.4)
        fl = 6 * math.sin(6.283 * (t * 0.33 + k * 0.27)) * clamp01(p - 1)
        paste(base, pol["img"], pol["x"], pol["y"] - 140 * (1 - e) + fl,
              op * smooth(p / 0.5), scale=1.18 - 0.18 * e)


def draw_finale_front(base, t):
    a = CUTS[5]
    op, op_in, _ = scene_opacity(5, t)
    tl = t - a
    p = out_cubic((tl - 0.35) / 0.6)
    paste(base, A.hb, W / 2, 1078 + 20 * (1 - p), op * smooth((tl - 0.35) / 0.45),
          scale=0.94 + 0.06 * p)
    pd = (t - DAD_POP + 0.05) / 0.5
    if pd > 0:
        paste(base, A.dad, W / 2, 1272, op * smooth(pd / 0.3), scale=1.4 - 0.4 * out_back(pd, 2.2))
    p = out_cubic((tl - 1.3) / 0.5)
    paste(base, A.love, W / 2, 1470 + 16 * (1 - p), op * smooth((tl - 1.3) / 0.4))
    p = out_cubic((tl - 1.55) / 0.5)
    paste(base, A.kids, W / 2, 1542 + 16 * (1 - p), op * smooth((tl - 1.55) / 0.4))
    p = (tl - 1.9) / 0.45
    if p > 0:
        bob = 5 * math.sin(6.283 * 0.6 * (tl - 1.9))
        paste(base, A.cake, W / 2, 1668 + bob, op * smooth(p / 0.3), scale=0.6 + 0.4 * out_back(p, 2.0))
    draw_sparkles(base, t, DAD_POP + 0.1,
                  [(260, 1240), (830, 1205), (350, 1370), (745, 1372), (140, 1060), (945, 1100),
                   (560, 1150)], 9)


def render_frame(fi):
    t = fi / FPS
    base = A.bg.copy()
    draw_bokeh(base, t)
    if t < CUTS[1] + 0.3:
        op, _, _ = scene_opacity(0, t)
        draw_opening(base, t, op)
    for i, s in enumerate(A.scenes, start=1):
        if CUTS[i] - 0.3 <= t <= CUTS[i + 1] + 0.3:
            draw_photo_scene(base, s, t, i)
    if t >= CUTS[5] - 0.3:
        draw_finale_back(base, t)
        draw_confetti(base, fi, t)
        draw_finale_front(base, t)
    img = base.convert("RGB")
    # fade from / to black
    fade = min(smooth(t / 0.35), 1 - smooth((t - (DUR - 0.65)) / 0.6))
    if fade < 0.999:
        img = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), img, fade)
    return img


def frame_bytes(fi):
    return render_frame(fi).tobytes()


def main():
    mode = sys.argv[1]
    build_assets()
    if mode == "preview":
        outdir = os.path.join(HERE, "build", "preview")
        os.makedirs(outdir, exist_ok=True)
        for ts in sys.argv[2:]:
            fi = int(round(float(ts) * FPS))
            p = os.path.join(outdir, f"f_{float(ts):05.2f}.png")
            render_frame(fi).save(p)
            print(p)
        return
    out, music = sys.argv[2], sys.argv[3]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", music,
           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
           "-shortest", out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(os.cpu_count()) as pool:
        for k, buf in enumerate(pool.imap(frame_bytes, range(NFRAMES), chunksize=4)):
            ff.stdin.write(buf)
            if k % 60 == 0:
                print(f"frame {k}/{NFRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("done", out, "exit", ff.returncode)


if __name__ == "__main__":
    main()
