"""Render media/triplets.mp4 (+ one GIF per section): agents navigating to food, three panels per
section: reset (untrained gains), trained (real reward), trained (shuffled reward).

Every trajectory is recorded headlessly from the rc_lab code with the gains each experiment
produced. In each section all three panels start from the same position and heading toward the same
food (the same trial seed); the trial shown is the first seed from 100 upward on which the trained
agent reaches the food, so it is an example, not a typical trial. The success rates printed under
each panel are the experiments' own 40-trial numbers.

Usage: python3 experiments/perspective/make_video.py      (~5-10 min; needs ffmpeg)
Inputs: experiments/link_learning/results/seed3_gains.json (rerun_seed3_gains.py),
        experiments/perspective/results/ag2s_link_gains.json (extract_ag2s_gains.py),
        experiments/ag2s_confirm/results/learned_gains.json, confirm_summary.json,
        experiments/perspective/results/sim_rates_v2.json (sim_rates.mjs v2).
"""
import json, pathlib, pickle, shutil, subprocess, sys, tempfile, warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.chemotaxis import Body, World  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402
from rc_lab.agents.link_learning import ThreeFactorTriplet  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
RES = ROOT / "experiments/perspective/results"
MEDIA = ROOT / "media"
DT = 0.05
ARMS = ["untrained", "real", "shuffled"]
ARM_LABEL = {"untrained": "Reset: untrained gains", "real": "Trained: real reward", "shuffled": "Trained: shuffled reward"}
BODY_FAST = {"v_base": 0.5, "v_max": 1.2}
V2 = dict(model_version="v2", growth_rate=1e-11, model_kw={"v_set": 0.05})


def load(p):
    return json.loads((ROOT / p).read_text())


# ------------------------------------------------------------------ sections

def sections():
    esn = load("experiments/link_learning/results/seed3_gains.json")
    ag = load("experiments/perspective/results/ag2s_link_gains.json")
    cg = load("experiments/ag2s_confirm/results/learned_gains.json")
    cs = load("experiments/ag2s_confirm/results/confirm_summary.json")
    v2 = {str(r["wiring"]): r for r in load("experiments/perspective/results/sim_rates_v2.json")["rows"]}

    def esn_make(arm):
        t = ThreeFactorTriplet(3, mode="perturb", eta=0.1, sigma_xi=0.05)
        t.g = np.array(esn[arm])
        t.learning = False
        return t

    def ag_make(exp, w, **kw):
        def make(arm):
            a = Ag2SAgent(seed=w, **kw)
            a.g = np.array(ag[exp][str(w)][arm])
            return a
        return make

    def conf_make(w, **extra):
        def make(arm):
            a = Ag2SAgent(seed=w, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft", **extra)
            a.g = np.full(6, 4.0) if arm == "untrained" else np.array(cg[str(w)][arm])
            return a
        return make

    return [
        dict(key="1-esn-triplet-link-learning", title="ESN triplet: learning on the links only",
             sub="Three echo state networks, seed 3. Node perturbation changes only the six link gains (experiments/link_learning).",
             make=esn_make, warm=False, body={}, rates=esn["transfer"], rates_note="40 cold trials"),
        dict(key="2-ag2s-at-1v", title="Ag₂S triplet at 1 V: links pinned at the rail",
             sub="Wiring 4, loop gain 4, sensor gain 3, v1 junctions. The same rule barely moves anything (experiments/ag2s_links).",
             make=ag_make("ag2s_links", 4, loop_gain=4.0, sensor_gain=3.0), warm=False, body={},
             rates=ag["ag2s_links"]["4"]["transfer"], rates_note="40 cold trials"),
        dict(key="3-ag2s-at-0.1v", title="Ag₂S triplet at 0.1 V: learning from reward for the first time",
             sub="Wiring 6, soft link cap 0.1 V, sensor gain 3, v1 junctions (experiments/ag2s_lowv).",
             make=ag_make("ag2s_lowv", 6, loop_gain=1.0, sensor_gain=3.0, v_max=0.1, link_mode="soft"), warm=False,
             body={}, rates=ag["ag2s_lowv"]["6"]["transfer"], rates_note="40 cold trials"),
        dict(key="4-confirmatory-run-v1", title="Confirmatory run: a fresh wiring, warm start (v1 model)",
             sub="Wiring 15, sensor gain 6, wheel speed ×2, 20 s warm-up toward a decoy first (experiments/ag2s_confirm).",
             make=conf_make(15), warm=True, body=BODY_FAST, rates=cs["15"]["warm"], rates_note="40 warm trials"),
        dict(key="5-same-agents-on-v2", title="The same agents on the updated Ag₂S model (v2)",
             sub="Wiring 9, the gains learned on v1, junction model swapped to Ag2SNWNv2. Tuned for v1, so most skill is lost.",
             make=conf_make(9, **V2), warm=True, body=BODY_FAST,
             rates={a: v2["9"][a] for a in ARMS}, rates_note="40 warm trials, browser sim"),
    ]


# ------------------------------------------------------------------ recording

def record(ctrl, seed, warm, body_kw):
    rng = np.random.default_rng(seed)
    world, body = World(), Body(**body_kw)
    body.reset(np.array([5.0, 5.0]), rng.uniform(0, 2 * np.pi))
    ctrl.reset_state()
    frames, decoy = [], None
    if warm:
        decoy_rng = np.random.default_rng(int(rng.integers(1 << 30)))
        decoy = world.place_food(body.pos, 3.0, decoy_rng).copy()
        for _ in range(int(20.0 / DT)):
            mL, mR = ctrl.act(body.observe(world, DT), 1.0, DT)
            body.step(mL, mR, DT, world)
            frames.append(("warm", body.pos.copy(), body.theta, decoy.copy()))
    food = world.place_food(body.pos, 3.0, rng).copy()
    frames.append(("trial", body.pos.copy(), body.theta, food))
    reached, t = False, 0.0
    while t < 60.0 - 1e-9:
        mL, mR = ctrl.act(body.observe(world, DT), 1.0, DT)
        body.step(mL, mR, DT, world)
        t += DT
        frames.append(("trial", body.pos.copy(), body.theta, food))
        if world.dist(body.pos) < world.r_eat:
            reached = True
            break
    return {"frames": frames, "reached": reached, "t": t}


def record_section(sec, cache):
    if sec["key"] in cache:
        return cache[sec["key"]]
    for seed in range(100, 160):
        tr = record(sec["make"]("real"), seed, sec["warm"], sec["body"])
        if tr["reached"]:
            break
    runs = {"real": tr}
    for arm in ("untrained", "shuffled"):
        runs[arm] = record(sec["make"](arm), seed, sec["warm"], sec["body"])
    out = {"seed": seed, "runs": runs}
    cache[sec["key"]] = out
    print(f"{sec['key']}: trial seed {seed}; reached " +
          ", ".join(f"{a} {'%.1f s' % runs[a]['t'] if runs[a]['reached'] else 'no'}" for a in ARMS), flush=True)
    return out


# ------------------------------------------------------------------ rendering

W, H, FPS = 1280, 720, 30
BG, INK, MUTED, LINE = (247, 244, 238), (43, 45, 53), (107, 110, 120), (228, 222, 210)
TEAL, GOLD, RUST, CARD = (47, 143, 136), (201, 154, 30), (180, 85, 47), (255, 253, 249)
ARM_COL = {"untrained": MUTED, "real": TEAL, "shuffled": GOLD}
FD = pathlib.Path(__import__("matplotlib").__file__).parent / "mpl-data/fonts/ttf"
F = {k: ImageFont.truetype(str(FD / f), s) for k, (f, s) in {
    "h1": ("DejaVuSans-Bold.ttf", 34), "h2": ("DejaVuSans-Bold.ttf", 26), "b": ("DejaVuSans.ttf", 19),
    "s": ("DejaVuSans.ttf", 16), "sb": ("DejaVuSans-Bold.ttf", 17), "big": ("DejaVuSans-Bold.ttf", 44),
    "xs": ("DejaVuSans.ttf", 14)}.items()}
P, PX, PY = 380, [40, 450, 860], 168          # panel size and positions
WARM_SPF, TRIAL_SPF = 8, 3                     # simulation steps per video frame


def grad_img(food):
    ys, xs = np.mgrid[0:P, 0:P]
    x, y = (xs + 0.5) / P * 10, 10 - (ys + 0.5) / P * 10
    c = np.exp(-np.hypot(x - food[0], y - food[1]))[..., None]
    base = np.array([250, 247, 240.0])
    tint = np.array([180, 70, 80.0])
    return Image.fromarray((base - tint * c).clip(0, 255).astype(np.uint8))


def to_px(p, k):
    return PX[k] + p[0] / 10 * P, PY + (1 - p[1] / 10) * P


def wrap(d, text, font, x, y, width, fill):
    words, line = text.split(), ""
    for wd in words:
        t = (line + " " + wd).strip()
        if d.textlength(t, font=font) > width and line:
            d.text((x, y), line, font=font, fill=fill)
            y += font.size + 6
            line = wd
        else:
            line = t
    d.text((x, y), line, font=font, fill=fill)


def card(lines, sub=None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    y = 250 if sub else 290
    for txt, font, col in lines:
        tw = d.textlength(txt, font=font)
        d.text(((W - tw) / 2, y), txt, font=font, fill=col)
        y += font.size + 16
    if sub:
        for s in sub:
            tw = d.textlength(s, font=F["b"])
            d.text(((W - tw) / 2, y + 10), s, font=F["b"], fill=MUTED)
            y += 30
    return im


def section_frames(n, sec, rec):
    runs = rec["runs"]
    idx = {a: 0 for a in ARMS}
    grads = {}
    # frame schedule: walk each run's frames; warm at WARM_SPF, trial at TRIAL_SPF; hold 2 s at end
    n_warm = int(20.0 / DT) if sec["warm"] else 0
    sched = list(range(0, n_warm, WARM_SPF)) + list(range(n_warm, n_warm + int(60 / DT) + 1, TRIAL_SPF))
    longest = max(len(r["frames"]) for r in runs.values())
    sched = [s for s in sched if s < longest] + [longest - 1] * (2 * FPS)
    for step in sched:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((40, 26), f"{n}. {sec['title']}", font=F["h2"], fill=INK)
        wrap(d, sec["sub"], F["s"], 40, 66, W - 80, MUTED)
        phase_all = "warm" if step < n_warm else "trial"
        for k, a in enumerate(ARMS):
            fr = runs[a]["frames"]
            i = min(step, len(fr) - 1)
            ph, pos, th, food = fr[i]
            key = (a, tuple(np.round(food, 4)))
            if key not in grads:
                grads[key] = grad_img(food)
            im.paste(grads[key], (PX[k], PY))
            d.rectangle([PX[k], PY, PX[k] + P, PY + P], outline=LINE, width=2)
            d.text((PX[k], PY - 30), ARM_LABEL[a], font=F["sb"], fill=ARM_COL[a])
            # paths: warm-up grey, trial ink
            wpts = [to_px(f[1], k) for f in fr[:min(i, n_warm) + 1] if f[0] == "warm"]
            tpts = [to_px(f[1], k) for f in fr[n_warm:i + 1]] if i >= n_warm else []
            if len(wpts) > 1:
                d.line(wpts, fill=(170, 170, 176), width=2)
            if len(tpts) > 1:
                d.line(tpts, fill=INK, width=3)
            fx, fy = to_px(food, k)
            r = 0.3 / 10 * P
            if ph == "warm":
                d.ellipse([fx - r, fy - r, fx + r, fy + r], outline=MUTED, width=2)
            else:
                d.ellipse([fx - r, fy - r, fx + r, fy + r], fill=GOLD)
            x, y = to_px(pos, k)
            hx, hy = np.cos(th), -np.sin(th)
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=TEAL, outline=INK)
            d.line([x, y, x + 15 * hx, y + 15 * hy], fill=INK, width=3)
            # status under the panel
            tt = max(0, i - n_warm) * DT
            done = i == len(fr) - 1 and step >= len(fr) - 1
            if ph == "warm":
                st, col = f"warming up toward a decoy · {i * DT:4.1f} s", MUTED
            elif done and runs[a]["reached"]:
                st, col = f"reached the food in {runs[a]['t']:.1f} s", TEAL
            elif done:
                st, col = "not reached in 60 s", RUST
            else:
                st, col = f"searching · {tt:4.1f} s", INK
            d.text((PX[k], PY + P + 10), st, font=F["sb"], fill=col)
            d.text((PX[k], PY + P + 36), f"success over {sec['rates_note']}: {sec['rates'][a]:.2f}",
                   font=F["s"], fill=MUTED)
        foot = ("Warm-up shown at ×8" if phase_all == "warm" else "Trial shown at ×4.5") + \
            f" · same start and food in all three panels (trial seed {rec['seed']}, first seed where the trained agent succeeds)"
        d.text((40, H - 34), foot, font=F["xs"], fill=MUTED)
        yield im


def render(secs, recs, tmp):
    n = 0
    segs = []

    def put(im, k=1):
        nonlocal n
        for _ in range(k):
            im.save(tmp / f"f{n:05d}.png")
            n += 1
    put(card([("Reservoir Triplets", F["big"], INK),
              ("Three coupled reservoirs steering toward food without a trained readout", F["b"], MUTED)],
             ["Each section: the same trial for reset, trained and shuffled-reward link gains.",
              "Recorded from the rc_lab code with the gains each experiment produced."]), int(3.5 * FPS))
    for i, sec in enumerate(secs, 1):
        put(card([(f"{i}. {sec['title']}", F["h2"], INK)], [sec["sub"]]), int(2.5 * FPS))
        start = n / FPS
        for im in section_frames(i, sec, recs[sec["key"]]):
            put(im)
        segs.append({"key": sec["key"], "start": round(start, 2), "end": round(n / FPS, 2)})
    put(card([("Reservoir Triplets · a perspective", F["h2"], INK),
              ("Von Simmons · Claude Fable 5.2 · assembled by Claude Opus 5.5", F["b"], MUTED),
              ("corellialab.github.io/triplets_v1", F["b"], TEAL)]), int(4 * FPS))
    return segs


def main():
    cache_p = RES / "video_runs.pkl"
    cache = pickle.loads(cache_p.read_bytes()) if cache_p.exists() else {}
    secs = sections()
    recs = {s["key"]: record_section(s, cache) for s in secs}
    cache_p.write_bytes(pickle.dumps(cache))
    MEDIA.mkdir(exist_ok=True)
    (MEDIA / "gifs").mkdir(exist_ok=True)
    tmp = pathlib.Path(tempfile.mkdtemp())
    try:
        segs = render(secs, recs, tmp)
        mp4 = MEDIA / "triplets.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "f%05d.png"),
                        "-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(mp4)], check=True)
        mid = segs[3]
        poster_t = mid["start"] + (mid["end"] - mid["start"]) * 0.7
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(poster_t), "-i", str(mp4), "-frames:v", "1",
                        "-q:v", "3", str(MEDIA / "poster.jpg")], check=True)
        for s in segs:   # one GIF per section, cut from the finished video, no title cards
            f = "fps=15,scale=640:-1:flags=lanczos"
            pal = tmp / "pal.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(s["start"]), "-to", str(s["end"]), "-i", str(mp4),
                            "-vf", f + ",palettegen=max_colors=96:stats_mode=diff", str(pal)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(s["start"]), "-to", str(s["end"]), "-i", str(mp4),
                            "-i", str(pal), "-lavfi", f + " [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                            "-loop", "0", str(MEDIA / "gifs" / f"{s['key']}.gif")], check=True)
        meta = {"segments": segs, "trials": {k: {"seed": v["seed"], **{a: {"reached": v["runs"][a]["reached"],
                "t": round(v["runs"][a]["t"], 2)} for a in ARMS}} for k, v in recs.items()}}
        (MEDIA / "video_segments.json").write_text(json.dumps(meta, indent=1))
        print("wrote", mp4, f"{mp4.stat().st_size / 1e6:.1f} MB")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
