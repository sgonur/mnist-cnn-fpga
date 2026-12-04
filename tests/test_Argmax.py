"""Argmax: winning_digit = index of the largest of 10 signed scores, combinational.

Designed by: Rishikesh Sethuraman

Strict > means the lowest index wins a tie, the same as numpy.argmax in
cnn_model. Checked with random scores, ties, all-equal, all-negative and the
extreme values, at the default width (21) and the FC layer's 24 bits.
"""

import random

import cocotb
import pytest
from cocotb.triggers import Timer

from common import param, run_cocotb


async def check(dut, scores):
    w = param("width_p", 21)
    for i, s in enumerate(scores):
        dut.scores[i].value = s & ((1 << w) - 1)
    await Timer(1, unit="ns")
    got = dut.winning_digit.value
    exp = scores.index(max(scores))  # first max
    assert got.is_resolvable, f"winning_digit is {got} for {scores}"
    assert int(got) == exp, f"argmax({scores}) = {int(got)}, expected {exp}"


def score_range():
    w = param("width_p", 21)
    return -(1 << (w - 1)), (1 << (w - 1)) - 1


@cocotb.test()
async def test_each_position(dut):
    """The winner in every slot, against all-negative and mixed backgrounds."""
    lo, hi = score_range()
    for k in range(10):
        for background, winner in ((lo, lo + 1), (-5, -4), (0, hi), (lo, hi)):
            scores = [background] * 10
            scores[k] = winner
            await check(dut, scores)


@cocotb.test()
async def test_ties(dut):
    """Lowest index wins on a tie."""
    lo, hi = score_range()
    await check(dut, [7] * 10)
    await check(dut, [lo] * 10)
    rng = random.Random(1)
    for _ in range(300):
        top = rng.randint(lo, hi)
        scores = [rng.randint(lo, top) for _ in range(10)]
        for k in rng.sample(range(10), rng.randint(2, 4)):
            scores[k] = top
        await check(dut, scores)


@cocotb.test()
async def test_random(dut):
    lo, hi = score_range()
    rng = random.Random(2)
    for _ in range(2000):
        await check(dut, [rng.randint(lo, hi) for _ in range(10)])
    for _ in range(500):  # all negative
        await check(dut, [rng.randint(lo, -1) for _ in range(10)])


@pytest.mark.parametrize("width_p", [21, 24])
def test_Argmax(width_p):
    run_cocotb("Argmax", ["Argmax.sv"], "test_Argmax", {"width_p": width_p}, tag=f"_w{width_p}")
