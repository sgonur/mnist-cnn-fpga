"""hex7seg: 4-bit value -> 7-segment pattern for one hex digit, combinational.

Designed by: Rishikesh Sethuraman

seg[0..6] are segments a..g, active low (0 lights the segment, as on the
Basys3 display). Checked for all 16 inputs against the usual hex patterns
(0-9, A, b, C, d, E, F).
"""

import cocotb
from cocotb.triggers import Timer

from common import run_cocotb

# Lit segments, bit 0 = a ... bit 6 = g (active high).
LIT = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07,
       0x7F, 0x6F, 0x77, 0x7C, 0x39, 0x5E, 0x79, 0x71]


def segments(bits):
    return "".join(s for i, s in enumerate("abcdefg") if bits >> i & 1)


@cocotb.test()
async def test_all_digits(dut):
    for n in range(16):
        dut.n.value = n
        await Timer(1, unit="ns")
        got = dut.seg.value
        assert got.is_resolvable, f"seg is {got} for n={n}"
        lit = ~int(got) & 0x7F
        assert lit == LIT[n], f"{n:X}: lit {segments(lit)}, expected {segments(LIT[n])}"


def test_hex7seg():
    run_cocotb("hex7seg", ["hex7seg.v"], "test_hex7seg")
