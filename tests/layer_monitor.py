"""layer_monitor: passive monitors on the handshakes between the CNN layers.

Designed by: Rishikesh Sethuraman

Attach a LayerMonitor to a cnn_core instance (the DUT itself in
test_cnn_core, dut.core in test_top). On every rising edge it records each
beat that crosses a layer boundary (valid & ready), so after a run it can
compare every layer's stream with the golden tensors from cnn_model.run_batch
and say at which layer a mismatch starts:

  L0     rx    -> pad1    uint8 pixels             l0_pixels  1x28x28
  L0     pad1  -> conv1   int8 padded input        l0_pad     1x32x32
  L1+L3  conv1 -> pool1   ReLU'd accumulators      l1_conv1   2x28x28
  L2     pool1 -> pad2    uint8                    l2_pool1   2x14x14
  L4 in  pad2  -> conv2   uint8 padded             l4_pad     2x16x16
  L4+L6  conv2 -> pool2   ReLU'd accumulators      l4_conv2   3x14x14
  L5     pool2 -> fc      uint8                    l5_pool2   3x7x7
  L7     fc_buffer at each result                  l7_flat    147
  L8     scores_o                                  l8_scores  10
  L9     digit_o                                   l9_digit
"""

import cocotb
import numpy as np
from cocotb.triggers import Event, RisingEdge

from common import to_signed

# Everything cnn_core needs, for run_cocotb.
CORE_SOURCES = [
    "cnn_core.sv", "pad_stream.sv", "conv1.sv", "conv2.sv", "maxpool.sv",
    "flatten_fc.sv", "Requantize.sv", "Argmax.sv", "MAC8_21.sv", "ReLU.sv",
    "delaybuffer.sv", "elastic.sv", "ram_1r1w_sync.sv", "ram_2r1w_sync.sv",
]
TOP_SOURCES = ["top.sv", "uart_rx.v"] + CORE_SOURCES

SCORE_BITS = 24


def _lanes(n):
    return lambda d: tuple((d[0] >> (8 * i)) & 0xFF for i in range(n))


def _signed(bits):
    return lambda d: tuple(to_signed(x, bits) for x in d)


# (label, valid wire, ready wire, data wires in cnn_core, decode, golden key)
TAPS = [
    ("L0 rx bytes", "valid_i", "ready_o", ["data_i"], _lanes(1), "l0_pixels"),
    ("L0 pad1", "pad1_valid_w", "pad1_ready_w", ["pad1_data_w"], _signed(8), "l0_pad"),
    ("L1+L3 conv1", "conv1_valid_w", "conv1_ready_w", ["conv1_data1_w", "conv1_data2_w"], _signed(21), "l1_conv1"),
    ("L2 pool1", "pool1_valid_w", "pool1_ready_w", ["pool1_data_w"], _lanes(2), "l2_pool1"),
    ("L4 pad2", "pad2_valid_w", "pad2_ready_w", ["pad2_data_w"], _lanes(2), "l4_pad"),
    ("L4+L6 conv2", "conv2_valid_w", "conv2_ready_w", ["conv2_data1_w", "conv2_data2_w", "conv2_data3_w"], _signed(22), "l4_conv2"),
    ("L5 pool2", "pool2_valid_w", "pool2_ready_w", ["pool2_data_w"], _lanes(3), "l5_pool2"),
]

# Frame shape [C, H, W] of each tap's stream, for LayerMonitor.tensor().
SHAPES = {
    "L0 rx bytes": (1, 28, 28),
    "L0 pad1": (1, 32, 32),
    "L1+L3 conv1": (2, 28, 28),
    "L2 pool1": (2, 14, 14),
    "L4 pad2": (2, 16, 16),
    "L4+L6 conv2": (3, 14, 14),
    "L5 pool2": (3, 7, 7),
}


def golden_stages(images, prm):
    """cnn_model.run_batch plus the raw pixels, keyed for LayerMonitor.report."""
    import cnn_model as cm
    images = np.asarray(images).reshape(-1, cm.IMG, cm.IMG)
    stages = cm.run_batch(images, prm)
    stages["l0_pixels"] = images.reshape(-1, 1, cm.IMG, cm.IMG).astype(np.int64)
    return stages


def unpack_scores(v):
    v = int(v)
    return [to_signed(v >> (SCORE_BITS * i), SCORE_BITS) for i in range(10)]


class LayerMonitor:
    def __init__(self, core, clk, snapshot_buffer=True):
        self.clk = clk
        self.core = core
        self.snapshot_buffer = snapshot_buffer
        self.taps = []
        for label, valid, ready, data, decode, key in TAPS:
            self.taps.append((
                label,
                getattr(core, valid),
                getattr(core, ready),
                [getattr(core, d) for d in data],
                decode,
                key,
            ))
        self.beats = {t[0]: [] for t in self.taps}
        self.unresolved = {t[0]: 0 for t in self.taps}
        self.beat_cycles = {t[0]: [] for t in self.taps}  # cycle of every beat, per tap
        self.results = []      # (digit, scores, fc_buffer) per frame
        self.result_cycles = []
        self.cycle = 0
        self.longest_stall = 0  # longest run of cycles with core.ready_o low
        self._events = {}       # (label, beat count) -> Event, see when_beats()
        self._task = None

    def start(self):
        self._task = cocotb.start_soon(self._run())
        return self

    def stop(self):
        if self._task is not None:
            self._task.cancel()
            self._task = None

    def when_beats(self, label, count):
        """An Event that is set on the rising edge where tap `label` takes its
        `count`-th beat (counted from the start of the monitor). A task waiting
        on it can then step through the next clock edges of a layer's work.
        """
        ev = Event()
        self._events[(label, count)] = ev
        return ev

    async def _run(self):
        core = self.core
        stall = 0
        while True:
            await RisingEdge(self.clk)
            self.cycle += 1
            for label, valid, ready, data, decode, _ in self.taps:
                if str(valid.value) != "1" or str(ready.value) != "1":
                    continue
                vals = [d.value for d in data]
                if not all(v.is_resolvable for v in vals):
                    self.unresolved[label] += 1
                    continue
                self.beats[label].append(decode([int(v) for v in vals]))
                self.beat_cycles[label].append(self.cycle)
                ev = self._events.pop((label, len(self.beats[label])), None)
                if ev is not None:
                    ev.set()

            if str(core.ready_o.value) == "1":
                stall = 0
            else:
                stall += 1
                self.longest_stall = max(self.longest_stall, stall)

            if str(core.valid_o.value) == "1" and str(core.ready_i.value) == "1":
                buf = None
                if self.snapshot_buffer:
                    buf = [int(core.fc.fc_buffer[i].value) for i in range(147)]
                self.results.append((int(core.digit_o.value), unpack_scores(core.scores_o.value), buf))
                self.result_cycles.append(self.cycle)

    # ------------------------------------------------------------------
    def tensor(self, label, frame=0):
        """The RTL beats of one frame on a tap, as an int array [C, H, W].

        Built only from what was captured on the RTL handshake (no model).
        Returns None if the frame is not complete.
        """
        c, h, w = SHAPES[label]
        beats = self.beats[label][frame * h * w:(frame + 1) * h * w]
        if len(beats) < h * w:
            return None
        return np.array(beats, dtype=np.int64).reshape(h, w, c).transpose(2, 0, 1)

    def report(self, stages, n_frames=None):
        """Compare every layer with the golden stages (cnn_model.run_batch).

        Returns a list of (label, ok, message), in pipeline order.
        """
        n = len(stages["l9_digit"]) if n_frames is None else n_frames
        out = []
        for label, _, _, _, _, key in self.taps:
            if key not in stages:
                continue
            exp = stages[key][:n]
            chans, h, w = exp.shape[1:]
            exp_beats = [tuple(int(x) for x in b) for b in exp.transpose(0, 2, 3, 1).reshape(-1, chans)]
            got = self.beats[label]
            msg, ok = f"{len(exp_beats)} beats match", True
            if self.unresolved[label]:
                ok, msg = False, f"{self.unresolved[label]} beats had X/Z data"
            else:
                for i, (g, e) in enumerate(zip(got, exp_beats)):
                    if g != e:
                        f, rest = divmod(i, h * w)
                        r, c = divmod(rest, w)
                        ok, msg = False, f"first mismatch frame {f} row {r} col {c}: got {g}, expected {e}"
                        break
                else:
                    extra = got[len(exp_beats):]
                    if len(got) < len(exp_beats):
                        ok, msg = False, f"{len(got)} beats, expected {len(exp_beats)}"
                    elif extra:
                        # A padder may already be emitting the next frame's top
                        # border (no input needed). That must be zeros, and less
                        # than a frame.
                        zero = tuple([0] * chans)
                        if len(extra) >= h * w or any(b != zero for b in extra):
                            ok, msg = False, f"{len(extra)} unexpected beats after the last frame"
                        else:
                            msg += f" (+{len(extra)} zero border beats of the next frame)"
            out.append((label, ok, msg))

        res = self.results[:n]
        if len(res) != n:
            out.append(("L7-L9 fc", False, f"{len(self.results)} results, expected {n}"))
            return out
        if self.snapshot_buffer:
            bad = [f for f, r in enumerate(res) if r[2] != [int(x) for x in stages["l7_flat"][f]]]
            out.append(("L7 flatten", not bad, f"buffer differs in frames {bad}" if bad else "fc_buffer matches"))
        bad = [f for f, r in enumerate(res) if r[1] != [int(x) for x in stages["l8_scores"][f]]]
        out.append(("L8 fc scores", not bad, f"scores differ in frames {bad}" if bad else "scores match"))
        bad = [f for f, r in enumerate(res) if r[0] != int(stages["l9_digit"][f])]
        out.append(("L9 argmax", not bad, f"digit differs in frames {bad}" if bad else "digits match"))
        return out

    def check(self, log, stages, n_frames=None):
        """Log one line per layer and fail on the first layer that is wrong."""
        rows = self.report(stages, n_frames)
        for label, ok, msg in rows:
            log.info(f"  {label:<13} {'ok ' if ok else 'BAD'}  {msg}")
        bad = [r for r in rows if not r[1]]
        assert not bad, f"first wrong layer: {bad[0][0]}: {bad[0][2]}"
