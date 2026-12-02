"""ram_2r1w_sync: 2 read / 1 write ports, synchronous (1-cycle) reads.

Designed by: Rishikesh Sethuraman

The convs and the FC layer read two weights per cycle from this RAM. Checks
write-then-read on both ports, independent read enables (each rd_data holds
when its rd_valid is low), read-during-write returns the OLD data
(read-first) on both ports, writes are ignored while reset_i is high, and
init_p = 1 loads the memory from a .mem file with $readmemh.
"""

import os
import random

import cocotb
import pytest
from cocotb.triggers import RisingEdge, Timer

import cnn_model as cm
from common import WEIGHTS, param, run_cocotb, start_clock_and_reset


def idle(dut):
    dut.wr_valid_i.value = 0
    dut.rd_valid1_i.value = 0
    dut.rd_valid2_i.value = 0
    dut.wr_addr_i.value = 0
    dut.rd_addr1_i.value = 0
    dut.rd_addr2_i.value = 0
    dut.wr_data_i.value = 0


async def write(dut, addr, data):
    dut.wr_valid_i.value = 1
    dut.wr_addr_i.value = addr
    dut.wr_data_i.value = data
    await RisingEdge(dut.clk_i)
    dut.wr_valid_i.value = 0


async def read2(dut, addr1, addr2):
    dut.rd_valid1_i.value = 1
    dut.rd_valid2_i.value = 1
    dut.rd_addr1_i.value = addr1
    dut.rd_addr2_i.value = addr2
    await RisingEdge(dut.clk_i)
    dut.rd_valid1_i.value = 0
    dut.rd_valid2_i.value = 0
    await Timer(1, unit="ns")
    return dut.rd_data1_o.value, dut.rd_data2_o.value


@cocotb.test()
async def test_mem_init(dut):
    """init_p = 1: contents come from filename_p (only in the .mem build).

    Runs first: the later tests write over the memory in the same simulation.
    """
    name = os.environ.get("RAM_INIT_FILE")
    if not name:
        return
    w, d = param("width_p", 8), param("depth_p", 16)
    expected = [int(v) & ((1 << w) - 1) for v in cm.read_mem(WEIGHTS / name, w)]
    assert len(expected) == d
    idle(dut)
    await start_clock_and_reset(dut)
    for a in range(0, d, 2):
        g1, g2 = await read2(dut, a, d - 1 - a)
        assert g1.is_resolvable and int(g1) == expected[a], f"mem[{a}] = {g1}, file has {expected[a]}"
        assert g2.is_resolvable and int(g2) == expected[d - 1 - a], f"mem[{d - 1 - a}] = {g2}"


@cocotb.test()
async def test_write_read_all(dut):
    w, d = param("width_p", 8), param("depth_p", 16)
    idle(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(1)
    model = {a: rng.getrandbits(w) for a in range(d)}
    for a, v in model.items():
        await write(dut, a, v)
    order = rng.sample(range(d), d)
    for a1, a2 in zip(order, reversed(order)):
        g1, g2 = await read2(dut, a1, a2)
        assert g1.is_resolvable and int(g1) == model[a1], f"port 1 mem[{a1}] = {g1}, expected {model[a1]}"
        assert g2.is_resolvable and int(g2) == model[a2], f"port 2 mem[{a2}] = {g2}, expected {model[a2]}"


@cocotb.test()
async def test_random_traffic(dut):
    """Simultaneous random reads on both ports and writes, against a model."""
    w, d = param("width_p", 8), param("depth_p", 16)
    idle(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(2)
    model = {}
    for a in range(d):  # initialise so every read is defined
        model[a] = rng.getrandbits(w)
        await write(dut, a, model[a])

    exp1 = exp2 = None  # values rd_data1_o / rd_data2_o should hold
    for _ in range(1000):
        we, re1, re2 = rng.random() < 0.5, rng.random() < 0.7, rng.random() < 0.7
        wa, ra1, ra2 = rng.randrange(d), rng.randrange(d), rng.randrange(d)
        if rng.random() < 0.2:
            ra1 = ra2 = wa  # both ports reading the address being written
        wd = rng.getrandbits(w)
        dut.wr_valid_i.value = int(we)
        dut.wr_addr_i.value = wa
        dut.wr_data_i.value = wd
        dut.rd_valid1_i.value = int(re1)
        dut.rd_addr1_i.value = ra1
        dut.rd_valid2_i.value = int(re2)
        dut.rd_addr2_i.value = ra2
        await RisingEdge(dut.clk_i)
        if re1:
            exp1 = model[ra1]  # read-first: old value even if wa == ra1
        if re2:
            exp2 = model[ra2]
        if we:
            model[wa] = wd
        await Timer(1, unit="ns")
        for port, exp in ((1, exp1), (2, exp2)):
            if exp is not None:
                got = getattr(dut, f"rd_data{port}_o").value
                assert got.is_resolvable and int(got) == exp, (
                    f"rd_data{port}_o = {got}, expected {exp} (ra1={ra1} ra2={ra2} we={we} wa={wa})"
                )


@cocotb.test()
async def test_read_hold(dut):
    """Each port holds its data while its own rd_valid is low."""
    idle(dut)
    await start_clock_and_reset(dut)
    await write(dut, 3, 0x5A)
    await write(dut, 4, 0x11)
    g1, g2 = await read2(dut, 3, 4)
    assert (int(g1), int(g2)) == (0x5A, 0x11)

    dut.rd_valid2_i.value = 1  # only port 2 reads; port 1 changes address but stays disabled
    dut.rd_addr1_i.value = 4
    dut.rd_addr2_i.value = 3
    await RisingEdge(dut.clk_i)
    dut.rd_valid2_i.value = 0
    await Timer(1, unit="ns")
    assert int(dut.rd_data1_o.value) == 0x5A, "rd_data1_o changed with rd_valid1_i=0"
    assert int(dut.rd_data2_o.value) == 0x5A, "rd_data2_o did not read address 3"


@cocotb.test()
async def test_write_ignored_in_reset(dut):
    idle(dut)
    await start_clock_and_reset(dut)
    await write(dut, 1, 0x22)
    dut.reset_i.value = 1
    await write(dut, 1, 0x99)
    dut.reset_i.value = 0
    g1, g2 = await read2(dut, 1, 1)
    assert (int(g1), int(g2)) == (0x22, 0x22)


@pytest.mark.parametrize(
    "width_p,depth_p,init_file",
    # conv1's weights (depth 50) and one FC pair (depth 294) test the .mem loading
    [(8, 16, None), (16, 28, None), (8, 5, None), (8, 50, "conv1_weight.mem"), (8, 294, "fc_weight01.mem")],
)
def test_ram_2r1w_sync(width_p, depth_p, init_file):
    params = {"width_p": width_p, "depth_p": depth_p, "init_p": int(bool(init_file))}
    if init_file:
        params["filename_p"] = f'"{init_file}"'
    run_cocotb(
        "ram_2r1w_sync",
        ["ram_2r1w_sync.sv"],
        "test_ram_2r1w_sync",
        params,
        tag=f"_w{width_p}_d{depth_p}" + ("_init" if init_file else ""),
        extra_env={"RAM_INIT_FILE": init_file} if init_file else None,
    )
