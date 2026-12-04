"""classify: recognise a drawn digit with the RTL CNN.

Designed by: Rishikesh Sethuraman

Put a drawing of a digit in scripts/mnist_input_png/, then from scripts/:

  .\\classify.py mnist_digit.png      (PowerShell; in cmd just classify.py ...)
  python classify.py mnist_digit.png
  .\\classify.py                      list the images in mnist_input_png/

  options: --no-waves (faster, no waveform)  --check (Python cross-check)
           --tamper-digit D (zero digit D's FC weights in the RTL's BRAM copy)

A bare name is looked up in scripts/mnist_input_png/ (also with a .png etc.
added, for names whose extension Windows hides); any other path works too.
The script reruns itself with the repo's .venv Python, and puts oss-cad-suite
(~/tools/oss-cad-suite or $OSS_CAD_SUITE) on PATH if iverilog is not there.

1. Image prep (Python, no CNN math). The drawing is turned into a 28x28
   MNIST-style image: grayscale, inverted if the background is light, noise
   thresholded away, cropped to the digit, thin pen strokes thickened to
   MNIST's stroke width, longest side scaled to 20 px, centred by centre of
   mass on a 28x28 black canvas. This is the "Image Prep" box of the
   proposal; the result is saved as a PNG so you can see exactly what the
   hardware received.
2. RTL. `top` (UART receiver + cnn_core, layers 0-9) is built with Icarus
   and run through cocotb (tests/sim_classify.py). The 784 pixels go in as
   8N1 serial frames on rx_serial_i, and the answer is read from the
   hardware's digit_o port when digit_valid_o pulses.
3. Proof. While it runs, the simulator writes sim_build/classify/rtl_log.txt
   from RTL nets only: every layer's handshake stream and feature maps, one
   conv1 pixel's MAC pass clock by clock, the ten FC accumulators, and which
   Python modules were loaded in the simulator (the golden model is not).
   --tamper-digit D zeroes digit D's 147 weights in the copy of
   fc_weightXY.mem that the RTL's BRAM loads; the hardware's score for D
   then drops to its bias, which no Python model would know about.

The answer always comes from the simulated RTL. --check additionally runs
the Python golden model (tests/cnn_model.py) on the same 28x28 pixels and
says whether it agrees. That is only a cross-check, labelled as such.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
INPUT_DIR = ROOT / "scripts" / "mnist_input_png"
VENV = ROOT / ".venv"
OUT = ROOT / "sim_build" / "classify"
WAVES = ROOT / "sim_build" / "top_classify" / "dump.fst"
PRESCALE = 4  # 32 cycles per UART bit; the real board uses 108 (115200 baud at 100 MHz)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")


# --------------------------------------------------------------------------
# 0. Environment: the repo's venv and the simulator
# --------------------------------------------------------------------------
def _relaunch_in_venv():
    """Rerun this script with .venv's Python (cocotb, numpy and Pillow are there).

    `classify.py x.png` on Windows starts the system Python through py.exe.
    """
    if os.environ.get("CLASSIFY_RELAUNCHED"):
        return
    try:
        if Path(sys.prefix).resolve() == VENV.resolve():
            return
    except OSError:
        pass
    for py in (VENV / "Scripts" / "python.exe", VENV / "bin" / "python"):
        if py.is_file():
            env = dict(os.environ, CLASSIFY_RELAUNCHED="1")
            try:
                code = subprocess.call([str(py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
            except KeyboardInterrupt:
                code = 130
            sys.exit(code)


if __name__ == "__main__":
    _relaunch_in_venv()

# Imported after the relaunch, since the system Python may not have them.
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(TESTS))  # common.py / layer_monitor.py; also reaches the simulator via PYTHONPATH


def find_simulator():
    """Put oss-cad-suite's bin/ and lib/ on PATH unless iverilog is already there."""
    if shutil.which("iverilog"):
        return
    for base in (os.environ.get("OSS_CAD_SUITE"), Path.home() / "tools" / "oss-cad-suite"):
        if base and shutil.which("iverilog", path=str(Path(base) / "bin")):
            os.environ["PATH"] = os.pathsep.join(
                [str(Path(base) / "bin"), str(Path(base) / "lib"), os.environ.get("PATH", "")])
            return
    sys.exit("iverilog not found: put oss-cad-suite in ~/tools/oss-cad-suite, set OSS_CAD_SUITE, or add it to PATH")


def rel(p):
    """`p` relative to the working directory when that is shorter to read."""
    try:
        return os.path.relpath(p)
    except ValueError:  # another drive
        return str(p)


# --------------------------------------------------------------------------
# 1. Inputs
# --------------------------------------------------------------------------
def list_inputs():
    return sorted(f for f in INPUT_DIR.glob("*") if f.suffix.lower() in IMAGE_EXTS)


def find_image(name):
    """A path as given, else the name in scripts/mnist_input_png/ (also with an
    image extension added, e.g. "mnist_digit.png" finds "mnist_digit.png.png")."""
    p = Path(name)
    cands = [p, INPUT_DIR / p.name] + [INPUT_DIR / (p.name + ext) for ext in IMAGE_EXTS]
    for c in cands:
        if c.is_file():
            return c.resolve()
    sys.exit(f"{name}: not found in {Path.cwd()} or {INPUT_DIR}")


def base_name(path):
    """File name without its image extension(s): mnist_digit.png.png -> mnist_digit."""
    name = path.name
    while Path(name).suffix.lower() in IMAGE_EXTS:
        name = name[:-len(Path(name).suffix)]
    return name or path.name


# --------------------------------------------------------------------------
# 2. Image prep
# --------------------------------------------------------------------------
STROKE_PX = 3.0  # minimum stroke width in the 20 px box (MNIST: 2.4 - 4.5, mean 3.3)


def _crop(g):
    """Crop to the bounding box of the non-zero pixels."""
    rows, cols = np.flatnonzero(g.any(axis=1)), np.flatnonzero(g.any(axis=0))
    return g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _stroke_width(mask):
    """Rough stroke width in pixels: 2 * area / boundary length."""
    inner = mask.copy()
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    inner[[0, -1], :] = False
    inner[:, [0, -1]] = False
    area = mask.sum()
    return 2.0 * area / max(area - inner.sum(), 1)


def _dilate(mask, r):
    """Binary dilation with a (2r+1) x (2r+1) square, via running sums (any r is cheap)."""
    k = 2 * r + 1
    m = mask.astype(np.int32)
    for axis in (0, 1):
        c = np.cumsum(np.pad(m, [(r + 1, r) if a == axis else (0, 0) for a in (0, 1)]), axis=axis)
        m = np.take(c, range(k, c.shape[axis]), axis=axis) - np.take(c, range(0, c.shape[axis] - k), axis=axis)
    return m > 0


def preprocess(path, threshold=0.2):
    """Screenshot of a digit -> 28x28 uint8, white digit on black, MNIST style."""
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA"))  # transparent -> white
    g = np.asarray(img.convert("L"), dtype=np.float64)

    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    if np.median(border) > 127:  # dark ink on a light background
        g = 255.0 - g
        border = 255.0 - border
    g = np.clip(g - np.median(border), 0, None)  # background -> 0
    if g.max() <= 0:
        raise ValueError(f"{path}: no digit found (the image is blank)")
    g = g * (255.0 / g.max())
    g[g < threshold * 255] = 0  # specks, JPEG noise, faint grid lines

    crop = _crop(g)

    # MNIST strokes are about 3.3 px wide in the 20 px box. A thin pen on a big
    # canvas would all but vanish when scaled down, so thicken it first.
    mask = crop > 0
    target = STROKE_PX * max(crop.shape) / 20.0
    width = _stroke_width(mask)
    if width < target:
        r = int(round((target - width) / 2))
        if r > 0:
            crop = _crop(np.where(_dilate(np.pad(mask, r), r), 255.0, 0.0))

    h, w = crop.shape
    scale = 20.0 / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = Image.fromarray(crop.astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)
    s = np.clip(np.asarray(small, dtype=np.float64), 0, None)
    s *= 255.0 / s.max()  # full-strength strokes after the anti-aliased resize

    ys, xs = np.indices(s.shape)
    cy, cx = (ys * s).sum() / s.sum(), (xs * s).sum() / s.sum()
    oy = int(np.clip(round(14 - cy), 0, 28 - s.shape[0]))
    ox = int(np.clip(round(14 - cx), 0, 28 - s.shape[1]))
    canvas = np.zeros((28, 28))
    canvas[oy:oy + s.shape[0], ox:ox + s.shape[1]] = s
    return np.clip(np.round(canvas), 0, 255).astype(np.uint8)


def save_preview(pixels, path):
    """The 28x28 the RTL receives, blown up 10x so it is easy to look at."""
    Image.fromarray(pixels).resize((280, 280), Image.Resampling.NEAREST).save(path)


# --------------------------------------------------------------------------
# 3. RTL
# --------------------------------------------------------------------------
def tamper_overrides(digit):
    """{file: text} for run_cocotb: digit's half of its fc_weightXY.mem set to 00.

    Digits 2k and 2k+1 share fc_weight{2k}{2k+1}.mem: 147 weights each, digit
    2k first. Only the copy in the build dir changes, never src/weights/.
    """
    from common import WEIGHTS
    name = f"fc_weight{digit & ~1}{digit | 1}.mem"
    with open(WEIGHTS / name, newline="") as f:
        lines = f.read().splitlines(keepends=True)
    assert len(lines) == 2 * 147, f"{name}: {len(lines)} lines, expected 294"
    for i in range(147 * (digit % 2), 147 * (digit % 2) + 147):
        lines[i] = "00" + lines[i][len(lines[i].rstrip("\r\n")):]
    return {name: "".join(lines)}


def run_rtl(pixel_file, names, waves, tamper=None):
    from common import run_cocotb
    from layer_monitor import TOP_SOURCES

    result_file, log_file = OUT / "result.json", OUT / "rtl_log.txt"
    result_file.unlink(missing_ok=True)
    env = {
        "CLASSIFY_PIXELS": str(pixel_file),
        "CLASSIFY_RESULT": str(result_file),
        "CLASSIFY_LOG": str(log_file),
        "CLASSIFY_NAMES": json.dumps(names),
        "CLASSIFY_PID": str(os.getpid()),
    }
    if tamper is not None:
        env["CLASSIFY_TAMPER"] = str(tamper)
    try:
        run_cocotb(
            "top", TOP_SOURCES, "sim_classify", {"prescale_p": PRESCALE},
            tag="_classify", waves=waves, extra_env=env,
            mem_overrides=tamper_overrides(tamper) if tamper is not None else None,
        )
    except Exception as e:  # the runner raises if the cocotb test failed
        if not result_file.is_file():
            sys.exit(f"\nthe RTL simulation failed: {e}\nsee the simulator output above and {rel(log_file)}")
    if not result_file.is_file():
        sys.exit(f"\nthe RTL simulation wrote no result; see the simulator output above and {rel(log_file)}")
    return json.loads(result_file.read_text()), log_file


# --------------------------------------------------------------------------
# 4. Report
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*",
                    help="drawings of digits; a bare name is looked up in scripts/mnist_input_png/")
    ap.add_argument("--no-waves", action="store_true", help="skip the waveform dump (faster)")
    ap.add_argument("--check", action="store_true",
                    help="also run the Python golden model as a labelled cross-check (never the answer)")
    ap.add_argument("--tamper-digit", type=int, choices=range(10), metavar="D",
                    help="zero digit D's FC weights in the BRAM copy the RTL loads (src/weights/ is untouched)")
    args = ap.parse_args()

    if not args.images:
        found = list_inputs()
        print(f"usage: classify.py <image> [...]   (images in {rel(INPUT_DIR)}):")
        for f in found:
            print(f"  {f.name}")
        if not found:
            print("  (none yet: save a drawing of a digit there)")
        return

    paths = [find_image(n) for n in args.images]
    find_simulator()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for path in paths:
        px = preprocess(path)
        preview = OUT / f"preprocessed_{base_name(path)}.png"
        save_preview(px, preview)
        frames.append(px)
        print(f"{path.name} -> 28x28 the RTL receives: {rel(preview)}")
    pixel_file = OUT / "pixels.bin"
    pixel_file.write_bytes(b"".join(f.tobytes() for f in frames))

    print(f"\nsimulating the RTL top (uart_rx -> cnn_core -> argmax) in Icarus Verilog for {len(frames)} image(s)"
          f" (about a minute per image) ...")
    if args.tamper_digit is not None:
        print(f"TAMPER: digit {args.tamper_digit}'s 147 FC weights are zeroed in the BRAM copy for this run")
    t0 = time.time()
    info, log_file = run_rtl(pixel_file, [p.name for p in paths], waves=not args.no_waves, tamper=args.tamper_digit)
    model_here = "cnn_model" in sys.modules  # checked before --check imports it
    print(f"done in {time.time() - t0:.0f} s\n")

    golden = None
    if args.check:
        import cnn_model as cm
        prm = cm.Params()
        golden = [cm.predict(f, prm) for f in frames]

    for n, res in enumerate(info["images"]):
        scores, digit = res["scores"], res["digit"]
        print(res["name"])
        print(f"  RTL      : {info['simulator']} via cocotb {info['cocotb']}, toplevel {info['toplevel']},"
              f" 784 bytes sent on {info['toplevel']}.rx_serial_i")
        cells = [f"{label} {got}/{exp}{'' if got == exp else ' <-- incomplete'}" for label, got, exp in res["layers"]]
        cells.append(f"L7-L8 fc {res['fc_mac_cycles']} MAC cycles")
        for i in range(0, len(cells), 4):
            print(("  layers   : " if i == 0 else "             ") + "   ".join(cells[i:i + 4]))
        cyc = f"{res['valid_cycle']:,}" if res.get("valid_cycle") is not None else "?"
        print(f"  result   : top.digit_valid_o rose on cycle {cyc} (t = {res['valid_time_ns']:,} ns),"
              f" top.digit_o = 4'b{res['digit_bits']}")
        print("  scores_o : " + "  ".join(f"{d}:{s}" for d, s in enumerate(scores)))
        runner_up = sorted(range(10), key=lambda d: scores[d], reverse=True)[1]
        print(f"  margin   : {scores[digit] - scores[runner_up]} over digit {runner_up}")
        print(f"  UART     : frame error {res['rx_frame_error']}, overrun error {res['rx_overrun_error']}"
              f"   ({res['cycles']:,} clock cycles for this image)")
        if args.tamper_digit is not None:
            print(f"  TAMPER   : score {args.tamper_digit} = {scores[args.tamper_digit]} (its weights are all zero)")
        if not res.get("traces_ok", True):
            print("  note     : part of the proof log could not be captured; see the log")
        if golden is not None:
            agree = "agrees" if golden[n] == digit else "DISAGREES"
            print(f"  cross-check only : Python golden model says {golden[n]} ({agree} with the RTL)")
        print(f"\n  Detected digit: {digit}\n")

    print(f"proof log : {rel(log_file)}  (layer streams, feature maps, conv1 MAC trace, FC accumulators)")
    if not args.no_waves:
        print(f"waveform  : {rel(WAVES)}")
    print(f"Python golden model (tests/cnn_model.py) loaded: simulator {'YES' if info['model_loaded'] else 'no'},"
          f" classify.py {'YES' if model_here else 'no'}")


if __name__ == "__main__":
    main()
