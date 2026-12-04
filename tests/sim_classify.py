"""sim_classify: the simulator side of scripts/classify.py.

Designed by: Rishikesh Sethuraman

Not a test (pytest only collects test_*.py). scripts/classify.py builds `top`
and runs this module inside the simulator. It feeds the preprocessed images
to the RTL exactly as a PC would over the serial port (8N1 frames on
top.rx_serial_i) and reads the answer off the RTL's own output ports
(top.digit_o when top.digit_valid_o pulses). Nothing here computes the CNN.

Everything written to the proof log is read from RTL nets through VPI while
the simulation runs:
  * the bytes cnn_core accepted, and every layer's handshake stream
    (LayerMonitor on top.core), as beat counts, cycles and feature maps;
  * one conv1 output pixel, clock by clock: the pixel and the weights fed
    to the two MACs and their accumulators, then bias, ReLU and the output
    register;
  * the ten FC accumulators (top.core.fc.MAC0..9) during the 147 MAC cycles,
    the biases, scores_o and digit_o;
  * which Python modules of this repo are loaded in the simulator process
    (the golden model cnn_model must not be).

Environment (set by classify.py):
  CLASSIFY_PIXELS  file of N x 784 uint8 pixels (28x28 raster order per image)
  CLASSIFY_RESULT  where to write the JSON summary
  CLASSIFY_LOG     where to write the proof log
  CLASSIFY_NAMES   JSON list of image names, for the log (optional)
  CLASSIFY_TAMPER  digit whose FC weights classify.py zeroed (optional)
  CLASSIFY_PID     process id of classify.py, for the log (optional)
"""

import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge
from cocotb.utils import get_sim_time

from common import CLK_PERIOD_NS, ROOT, SRC, param, start_clock_and_reset, to_signed, uart_send_byte
from layer_monitor import SCORE_BITS, SHAPES, TAPS, TOP_SOURCES, LayerMonitor, unpack_scores

PIXELS_PER_IMAGE = 784
DIGIT_TIMEOUT = 20000  # cycles from the last byte to digit_valid_o
TRACE_GRACE = 200      # extra cycles for the traces to finish after the digit
FC_INPUTS = 147
FC_EVERY = 21          # log the FC accumulators every this many MAC cycles
RAMP = " .:-=+*#%@"    # ASCII shades, darkest to brightest


def sval(sig):
    """Signed value of an RTL net, or None if it holds X/Z."""
    v = sig.value
    return v.to_signed() if v.is_resolvable else None


def uval(sig):
    v = sig.value
    return int(v) if v.is_resolvable else None


# --------------------------------------------------------------------------
# Traces (each waits for a beat count on a layer handshake, then steps clocks)
# --------------------------------------------------------------------------
async def trace_conv1(conv, clk, mon, start):
    """One conv1 output pixel, read off conv1_inst on every clock of its MAC pass.

    `start` is set on the edge where pad1 hands conv1 the pixel that completes
    the 5x5 window (conv1's start_w, which also clears the accumulators). The
    next 25 edges are the COUNTING cycles (counter_q = 0..24), the 26th is
    DONE (full sums, bias, ReLU), and after the 27th the output register and
    valid_o hold the result. Values sampled at a rising edge are the ones of
    the cycle that edge ends. `x` is what MAC1 is fed (MAC1.data_i, which is
    window_w[tap_w]); MAC2 gets the same pixel.
    """
    t = {"rows": [], "error": None}
    try:
        await start.wait()
        t["start_cycle"] = mon.cycle
        for _ in range(25):
            await RisingEdge(clk)
            t["rows"].append({
                "cycle": mon.cycle,
                "counter_q": uval(conv.counter_q),
                "tap_w": uval(conv.tap_w),
                "x": sval(conv.MAC1.data_i),
                "w1": sval(conv.filterweight1_o),
                "w2": sval(conv.filterweight2_o),
                "mac1": sval(conv.mac1_o),
                "mac2": sval(conv.mac2_o),
            })
        await RisingEdge(clk)  # DONE
        t["done"] = {name: sval(getattr(conv, name)) for name in
                     ("mac1_o", "mac2_o", "bias1_w", "bias2_w", "sum1_w", "sum2_w", "relu1_w", "relu2_w")}
        t["done"]["cycle"] = mon.cycle
        await RisingEdge(clk)  # output register loaded
        t["out"] = {
            "cycle": mon.cycle,
            "pipelineDFF1_o": sval(conv.pipelineDFF1_o),
            "pipelineDFF2_o": sval(conv.pipelineDFF2_o),
            "valid_o": str(conv.valid_o.value),
        }
    except Exception as e:  # keep the classification going; the log says what failed
        t["error"] = repr(e)
    return t


async def trace_fc(fc, clk, mon, start):
    """The ten FC accumulators, read off fc.MAC0..9 during the MAC pass.

    `start` is set on the edge where pool2 hands over the frame's 49th beat
    (flatten_fc's mac_start_w, which also clears the accumulators). The next
    147 edges are the MAC cycles (mac_counter_q = 0..146), the 148th is DONE
    (full sums), and after the 149th scores_o, digit_o and valid_o are loaded.
    """
    t = {"rows": [], "error": None}
    try:
        await start.wait()
        t["start_cycle"] = mon.cycle
        macs = [getattr(fc, f"MAC{d}").mac_o for d in range(10)]
        for k in range(FC_INPUTS + 1):
            await RisingEdge(clk)
            if k % FC_EVERY == 0 or k == FC_INPUTS:
                t["rows"].append({
                    "k": k,
                    "cycle": mon.cycle,
                    "mac_counter_q": uval(fc.mac_counter_q),
                    "acc": [sval(m) for m in macs],
                })
        try:
            t["bias"] = [to_signed(int(fc.fc_bias[d].value), SCORE_BITS) for d in range(10)]
        except Exception as e:
            t["bias_error"] = repr(e)
        await RisingEdge(clk)  # scores_o / digit_o / valid_o loaded
        t["out"] = {
            "cycle": mon.cycle,
            "scores_o": unpack_scores(fc.scores_o.value),
            "digit_o": uval(fc.digit_o),
            "valid_o": str(fc.valid_o.value),
        }
    except Exception as e:
        t["error"] = repr(e)
    return t


def pick_pixel(image):
    """Output pixel for the conv1 close-up: the brightest input pixel nearest
    the centre, so its 5x5 window lies on the stroke. Input analysis only."""
    a = np.asarray(image, dtype=np.int64).reshape(28, 28)
    ys, xs = np.nonzero(a >= 0.8 * a.max())
    i = int(np.argmin((ys - 13.5) ** 2 + (xs - 13.5) ** 2))
    return int(ys[i]), int(xs[i])


# --------------------------------------------------------------------------
# Log formatting
# --------------------------------------------------------------------------
def ascii_map(m):
    """One 2D map as ASCII shades, two characters per pixel."""
    top = max(int(m.max()), 1)
    rows = []
    for row in m:
        rows.append("".join(2 * (RAMP[0] if v <= 0 else RAMP[1 + min(len(RAMP) - 2, (len(RAMP) - 2) * int(v) // top)])
                            for v in row))
    return rows


def number_grid(m, width=4):
    return ["".join(f"{int(v):>{width}}" for v in row) for row in m]


def side_by_side(blocks, titles, gap=4):
    widths = [max(len(r) for r in b) for b in blocks]
    out = ["".join(t.ljust(w + gap) for t, w in zip(titles, widths)).rstrip()]
    for rows in zip(*blocks):
        out.append("".join(r.ljust(w + gap) for r, w in zip(rows, widths)).rstrip())
    return out


def file_hashes(paths):
    return [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()[:16]) for p in paths if p.is_file()]


def repo_modules():
    """Python modules from this repo (outside .venv) loaded in this process."""
    out = []
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        try:
            p = Path(f).resolve()
            p.relative_to(ROOT)
        except (ValueError, OSError):
            continue
        if ".venv" not in p.parts:
            out.append((name, p.relative_to(ROOT).as_posix()))
    return sorted(out)


class ProofLog:
    """Plain-text log, flushed after every section so a crash still leaves it."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, line=""):
        self.f.write(line + "\n")

    def lines(self, rows, indent="    "):
        for r in rows:
            self(indent + r)

    def section(self, title):
        self()
        self(title)
        self("-" * len(title))

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()


def log_header(log, dut, n_images, tamper):
    log("RTL proof log for scripts/classify.py")
    log("=====================================")
    log("Written by tests/sim_classify.py running inside the simulator process. Every")
    log("value below was read from an RTL net through VPI during the simulation.")
    log()
    log(f"simulator      : {cocotb.SIM_NAME} {cocotb.SIM_VERSION} (cocotb {cocotb.__version__})")
    log(f"process        : simulator pid {os.getpid()}, classify.py pid {os.environ.get('CLASSIFY_PID', '?')}")
    log(f"toplevel       : {dut._name}, prescale_p = {param('prescale_p', 4)} "
        f"({8 * param('prescale_p', 4)} cycles per UART bit), clock period {CLK_PERIOD_NS} ns")
    log(f"images         : {n_images}, sent as 784 8N1 frames each on {dut._name}.rx_serial_i")
    log(f"answer read at : {dut._name}.digit_o when {dut._name}.digit_valid_o pulses")
    if tamper is not None:
        log(f"TAMPERED       : digit {tamper}'s 147 FC weights were zeroed in this run's copy of "
            f"fc_weight{tamper & ~1}{tamper | 1}.mem (src/weights/ is unchanged)")
    log()
    log("compiled RTL (sha256, first 16 hex):")
    for name, h in file_hashes([SRC / s for s in TOP_SOURCES]):
        log(f"    {h}  src/{name}")
    log("weights loaded by $readmemh from the build dir (sha256, first 16 hex):")
    weights = SRC / "weights"
    for name, h in file_hashes(sorted(Path.cwd().glob("*.mem"))):
        same = (weights / name).is_file() and hashlib.sha256((weights / name).read_bytes()).hexdigest()[:16] == h
        log(f"    {h}  {name}{'' if same else '   <-- differs from src/weights/' + name}")
    log.flush()


def log_tamper(log, fc, tamper):
    log.section(f"Tamper check: fc.WeightRam{tamper & ~1}{tamper | 1}.mem, digit {tamper}'s half")
    try:
        ram = getattr(fc, f"WeightRam{tamper & ~1}{tamper | 1}")
        off = FC_INPUTS * (tamper % 2)
        vals = [uval(ram.mem[off + i]) for i in range(FC_INPUTS)]
        log(f"    entries {off}..{off + FC_INPUTS - 1}: {sum(v == 0 for v in vals)}/{FC_INPUTS} are zero in the BRAM")
        log(f"    so MAC{tamper} adds nothing and score {tamper} must equal fc_bias[{tamper}]")
    except Exception as e:
        log(f"    could not read the BRAM: {e!r}")
    log.flush()


def frame_stats(mon, label, n):
    c, h, w = SHAPES[label]
    beats = mon.beats[label][n * h * w:(n + 1) * h * w]
    cycles = mon.beat_cycles[label][n * h * w:(n + 1) * h * w]
    vals = [x for b in beats for x in b]
    return {
        "beats": len(beats), "expected": h * w,
        "first": cycles[0] if cycles else None, "last": cycles[-1] if cycles else None,
        "lo": min(vals) if vals else None, "hi": max(vals) if vals else None,
    }


def log_image(log, n, name, mon, res, conv, fc, pixel, tamper):
    log()
    log("=" * 78)
    log(f"Image {n}: {name}")
    log("=" * 78)

    # Input the core accepted
    x = mon.tensor("L0 rx bytes", n)
    st = frame_stats(mon, "L0 rx bytes", n)
    log.section("Input: the bytes top.core accepted (core.valid_i & core.ready_o, core.data_i)")
    log(f"    {st['beats']}/{st['expected']} bytes, cycles {st['first']}..{st['last']}")
    if x is not None:
        log.lines(ascii_map(x[0]))

    # Layer handshakes
    log.section("Layer handshakes captured on top.core (valid & ready on a rising edge)")
    log(f"    {'layer':<12} {'valid / ready wire':<30} {'beats':>10}  {'cycles':<17} {'values'}")
    for label, valid, ready, data, _, _ in TAPS:
        st = frame_stats(mon, label, n)
        ok = "" if st["beats"] == st["expected"] else "  <-- incomplete"
        cyc = f"{st['first']}..{st['last']}" if st["first"] is not None else "-"
        rng = f"{st['lo']}..{st['hi']}" if st["lo"] is not None else "-"
        log(f"    {label:<12} {valid + ' / ' + ready:<30} {st['beats']:>4}/{st['expected']:<5}  {cyc:<17} {rng}{ok}")
    if fc.get("rows"):
        log(f"    {'L7-L8 fc':<12} {'fc.mac_counter_q':<30} {FC_INPUTS:>4} MAC cycles  "
            f"{fc['rows'][0]['cycle']}..{fc['rows'][-1]['cycle']}")

    # Feature maps
    c1, p1 = mon.tensor("L1+L3 conv1", n), mon.tensor("L2 pool1", n)
    c2, p2 = mon.tensor("L4+L6 conv2", n), mon.tensor("L5 pool2", n)
    if c1 is not None:
        log.section("conv1 + ReLU output stream (core.conv1_data1_w / data2_w), 2 x 28x28")
        log.lines(side_by_side([ascii_map(m) for m in c1], [f"filter {i}  (max {int(m.max())})" for i, m in enumerate(c1)]))
    if p1 is not None:
        log.section("pool1 output stream (core.pool1_data_w, after requantize), 2 x 14x14 uint8")
        log.lines(side_by_side([number_grid(m) for m in p1], [f"channel {i}" for i in range(len(p1))]))
    if c2 is not None:
        log.section("conv2 + ReLU output stream (core.conv2_data1_w..3_w), 3 x 14x14")
        log.lines(side_by_side([ascii_map(m) for m in c2], [f"filter {i}  (max {int(m.max())})" for i, m in enumerate(c2)]))
    if p2 is not None:
        log.section("pool2 output stream (core.pool2_data_w) = what the FC layer receives, 3 x 7x7 uint8")
        log.lines(side_by_side([number_grid(m) for m in p2], [f"channel {i}" for i in range(len(p2))]))
    log.flush()

    # conv1 close-up
    r, c = pixel
    log.section(f"conv1 close-up: output pixel row {r} col {c}, read off top.core.conv1_inst every clock")
    if conv.get("error"):
        log(f"    trace failed: {conv['error']}")
    rows = conv.get("rows", [])
    if rows:
        log(f"    start_w fired on cycle {conv['start_cycle']} (pad1 beat {(r + 4) * 32 + (c + 4) + 1} of the 32x32 frame)")
        log(f"    {'cycle':>8} {'counter_q':>9} {'tap_w':>5} {'MAC1.data_i':>11} {'weight1':>8} {'weight2':>8}"
            f" {'mac1_o':>8} {'mac2_o':>8}")
        for row in rows:
            log(f"    {row['cycle']:>8} {row['counter_q']!s:>9} {row['tap_w']!s:>5} {row['x']!s:>11} {row['w1']!s:>8}"
                f" {row['w2']!s:>8} {row['mac1']!s:>8} {row['mac2']!s:>8}")
    done = conv.get("done")
    if rows and done:
        # Arithmetic on the values just read: is each accumulator step the
        # product the MAC was fed in the cycle before?
        m1 = [row["mac1"] for row in rows] + [done["mac1_o"]]
        m2 = [row["mac2"] for row in rows] + [done["mac2_o"]]
        good = sum(None not in (row["x"], row["w1"], row["w2"], m1[k], m1[k + 1], m2[k], m2[k + 1])
                   and m1[k + 1] - m1[k] == row["x"] * row["w1"] and m2[k + 1] - m2[k] == row["x"] * row["w2"]
                   for k, row in enumerate(rows))
        log(f"    accumulators cleared by start_w: {'yes' if (m1[0], m2[0]) == (0, 0) else 'NO'};"
            f" steps where mac_o grew by exactly data_i x weight: {good}/{len(rows)}")
        log(f"    DONE  (cycle {done['cycle']}):  mac1_o {done['mac1_o']} + bias1_w {done['bias1_w']}"
            f" = sum1_w {done['sum1_w']} -> relu1_w {done['relu1_w']}")
        log(f"                         mac2_o {done['mac2_o']} + bias2_w {done['bias2_w']}"
            f" = sum2_w {done['sum2_w']} -> relu2_w {done['relu2_w']}")
    if len(rows) == 25:
        # Tap k of the kernel (PyTorch order, row-major from the top left) is
        # fed in COUNTING cycle k, so the 25 MAC inputs are the 5x5 patch.
        patch = [[rows[5 * i + j]["x"] for j in range(5)] for i in range(5)]
        pad = mon.tensor("L0 pad1", n)
        same = pad is not None and patch == [[int(v) for v in row] for row in pad[0, r:r + 5, c:c + 5]]
        log("    the 25 pixels MAC1 was fed, as the 5x5 patch (int8 = pixel ^ 0x80):")
        for row in patch:
            log("      " + "".join(f"{v!s:>6}" for v in row))
        log(f"    same as the padded input rows {r}..{r + 4}, cols {c}..{c + 4} on the pad1 -> conv1 handshake:"
            f" {'yes' if same else 'NO'}")
    if conv.get("out"):
        o = conv["out"]
        log(f"    output register (cycle {o['cycle']}): pipelineDFF1_o {o['pipelineDFF1_o']}, "
            f"pipelineDFF2_o {o['pipelineDFF2_o']}, valid_o {o['valid_o']}")
        if c1 is not None:
            same = (o["pipelineDFF1_o"], o["pipelineDFF2_o"]) == (int(c1[0, r, c]), int(c1[1, r, c]))
            log(f"    conv1 stream beat for ({r}, {c}): ({int(c1[0, r, c])}, {int(c1[1, r, c])})"
                f"  {'= the output register' if same else '<-- differs from the output register'}")
    log.flush()

    # FC race
    log.section("FC layer: the ten accumulators top.core.fc.MAC0..MAC9.mac_o during the MAC pass")
    if fc.get("error"):
        log(f"    trace failed: {fc['error']}")
    if fc.get("bias_error"):
        log(f"    could not read fc.fc_bias: {fc['bias_error']}")
    if fc.get("rows"):
        log(f"    mac_start_w fired on cycle {fc['start_cycle']} (pool2 beat 49 of this frame)")
        log(f"    {'cycle':>8} {'MAC cycles':>10}  " + "".join(f"{'MAC' + str(d):>8}" for d in range(10)))
        for row in fc["rows"]:
            log(f"    {row['cycle']:>8} {row['k']:>10}  " + "".join(f"{v!s:>8}" for v in row["acc"]))
    if fc.get("bias"):
        log(f"    {'fc_bias':>8} {'':>10}  " + "".join(f"{b:>8}" for b in fc["bias"]))
    if fc.get("out"):
        o = fc["out"]
        log(f"    {'scores_o':>8} {'':>10}  " + "".join(f"{s:>8}" for s in o["scores_o"]))
        if fc.get("rows") and fc.get("bias"):
            final = fc["rows"][-1]["acc"]
            ok = all(a is not None and to_signed(a + b, SCORE_BITS) == s for a, b, s in zip(final, fc["bias"], o["scores_o"]))
            log(f"    final mac_o + fc_bias = scores_o for all ten digits: {'yes' if ok else 'NO'}")
        best = max(range(10), key=lambda d: o["scores_o"][d])
        log(f"    largest score: digit {best}; fc.digit_o = {o['digit_o']} (Argmax), fc.valid_o = {o['valid_o']}"
            f" on cycle {o['cycle']}")
        if tamper is not None:
            log(f"    tampered digit {tamper}: score {o['scores_o'][tamper]}, fc_bias {fc['bias'][tamper] if fc.get('bias') else '?'}")
    log.flush()

    # Result
    log.section("Result at the top-level ports")
    log(f"    top.digit_valid_o = 1 on cycle {res['valid_cycle']} (t = {res['valid_time_ns']:,} ns)")
    log(f"    top.digit_o       = 4'b{res['digit_bits']} = {res['digit']}")
    log(f"    top.rx_frame_error_o = {res['rx_frame_error']}, top.rx_overrun_error_o = {res['rx_overrun_error']}")
    log()
    log(f"    Detected digit: {res['digit']}")
    log.flush()


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------
@cocotb.test()
async def classify(dut):
    data = Path(os.environ["CLASSIFY_PIXELS"]).read_bytes()
    assert len(data) % PIXELS_PER_IMAGE == 0, f"{len(data)} bytes is not a whole number of 28x28 images"
    images = [data[i:i + PIXELS_PER_IMAGE] for i in range(0, len(data), PIXELS_PER_IMAGE)]
    names = json.loads(os.environ.get("CLASSIFY_NAMES", "[]"))
    names += [f"image {n}" for n in range(len(names), len(images))]
    tamper = int(os.environ["CLASSIFY_TAMPER"]) if os.environ.get("CLASSIFY_TAMPER") else None
    bit_cycles = 8 * param("prescale_p", 4)
    core = dut.core

    log = ProofLog(os.environ["CLASSIFY_LOG"])
    try:
        log_header(log, dut, len(images), tamper)
    except Exception:
        log(f"\n(writing the header failed)\n{traceback.format_exc()}")

    dut.rx_serial_i.value = 1  # UART idle
    await start_clock_and_reset(dut)
    mon = LayerMonitor(core, dut.clk_i, snapshot_buffer=False).start()
    if tamper is not None:
        log_tamper(log, core.fc, tamper)

    results = []
    for n, image in enumerate(images):
        pixel = pick_pixel(np.frombuffer(image, dtype=np.uint8))
        r, c = pixel
        conv_task = cocotb.start_soon(trace_conv1(
            core.conv1_inst, dut.clk_i, mon, mon.when_beats("L0 pad1", n * 1024 + (r + 4) * 32 + (c + 4) + 1)))
        fc_task = cocotb.start_soon(trace_fc(
            core.fc, dut.clk_i, mon, mon.when_beats("L5 pool2", (n + 1) * 49)))

        start = get_sim_time("ns")
        for p in image:  # 784 serial frames, one per pixel
            await uart_send_byte(dut.rx_serial_i, p, bit_cycles, dut.clk_i)
        for _ in range(DIGIT_TIMEOUT):
            await RisingEdge(dut.clk_i)
            if str(dut.digit_valid_o.value) == "1":
                break
        else:
            log(f"\nimage {n}: no top.digit_valid_o within {DIGIT_TIMEOUT} cycles of the last byte")
            log.close()
            raise AssertionError(f"image {n}: no digit_valid_o within {DIGIT_TIMEOUT} cycles")
        res = {
            "name": names[n],
            "digit": int(dut.digit_o.value),
            "digit_bits": str(dut.digit_o.value),
            "scores": unpack_scores(dut.scores_o.value),
            "rx_frame_error": int(dut.rx_frame_error_o.value),
            "rx_overrun_error": int(dut.rx_overrun_error_o.value),
            "cycles": round((get_sim_time("ns") - start) / CLK_PERIOD_NS),
            "valid_time_ns": round(get_sim_time("ns")),
        }
        for _ in range(TRACE_GRACE):  # let the monitor and the traces see this edge too
            await RisingEdge(dut.clk_i)
            if conv_task.done() and fc_task.done():
                break
        for task in (conv_task, fc_task):
            if not task.done():
                task.cancel()
        conv = conv_task.result() if conv_task.done() and not conv_task.cancelled() else {"error": "start edge never seen"}
        fc = fc_task.result() if fc_task.done() and not fc_task.cancelled() else {"error": "start edge never seen"}
        res["valid_cycle"] = mon.result_cycles[n] if len(mon.result_cycles) > n else None
        res["layers"] = []
        for label in SHAPES:
            st = frame_stats(mon, label, n)
            res["layers"].append([label, st["beats"], st["expected"]])
        res["fc_mac_cycles"] = FC_INPUTS if fc.get("rows") else 0
        res["traces_ok"] = not conv.get("error") and not fc.get("error")
        results.append(res)
        try:
            log_image(log, n, names[n], mon, res, conv, fc, pixel, tamper)
        except Exception:  # a log problem must not lose the RTL's answer
            log(f"\n(writing the log for image {n} failed)\n{traceback.format_exc()}")
            log(f"    Detected digit (top.digit_o): {res['digit']}")
            log.flush()
            res["traces_ok"] = False
        dut._log.info(f"image {n}: RTL digit_o = {res['digit']}")

    mon.stop()
    model_loaded = "cnn_model" in sys.modules
    try:
        mods = repo_modules()
    except Exception:
        mods = []
    # The answer first, so nothing below can lose it.
    Path(os.environ["CLASSIFY_RESULT"]).write_text(json.dumps({
        "simulator": f"{cocotb.SIM_NAME} {cocotb.SIM_VERSION}",
        "cocotb": cocotb.__version__,
        "toplevel": dut._name,
        "model_loaded": model_loaded,
        "repo_modules": [n for n, _ in mods],
        "images": results,
    }, indent=2) + "\n")

    try:
        log()
        log("=" * 78)
        log("Python in the simulator process")
        log("=" * 78)
        log("    modules from this repo that are loaded:")
        for name, path in mods:
            log(f"      {name:<16} {path}")
        log(f"    cnn_model (the Python golden model, tests/cnn_model.py) loaded: {'YES' if model_loaded else 'no'}")
        log(f"    torch loaded: {'YES' if 'torch' in sys.modules else 'no'}")
        log("    The only Python here drives top.rx_serial_i and reads RTL nets; the digit comes from top.digit_o.")
    except Exception:
        log(f"\n(writing the last section failed)\n{traceback.format_exc()}")
    log.close()
