"""uart: the Forencich AXI-stream UART (uart_rx + uart_tx), 8N1.

Designed by: Rishikesh Sethuraman

A bit lasts 8 * prescale clock cycles. top uses uart_rx as layer 0, fed by
the same uart_send_byte bit-banger the end-to-end test uses, so this checks:
  * rx: bytes sent with uart_send_byte come out on m_axis, in order, no errors
  * tx: bytes written to s_axis appear on txd as start, 8 data bits LSB first, stop
  * loopback: txd wired back to rxd returns every byte
  * a stop bit of 0 raises rx_frame_error and drops the byte
  * a second byte arriving while the first is still unread raises rx_overrun_error
"""

import random

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

from common import CLK_PERIOD_NS, param, run_cocotb, uart_send_byte


def bit_cycles():
    return 8 * param("prescale", 4)


async def setup(dut):
    dut.prescale.value = param("prescale", 4)
    dut.rxd.value = 1
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tdata.value = 0
    dut.m_axis_tready.value = 1
    # The Forencich module names its clock and reset clk/rst, not clk_i/reset_i.
    cocotb.start_soon(Clock(dut.clk, CLK_PERIOD_NS, unit="ns").start())
    dut.rst.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


class RxCollector:
    """Collects m_axis bytes and counts the rx error pulses."""

    def __init__(self, dut):
        self.dut, self.bytes, self.frame_errors, self.overruns = dut, [], 0, 0
        cocotb.start_soon(self._run())

    async def _run(self):
        dut = self.dut
        while True:
            await RisingEdge(dut.clk)
            if str(dut.m_axis_tvalid.value) == "1" and str(dut.m_axis_tready.value) == "1":
                self.bytes.append(int(dut.m_axis_tdata.value))
            self.frame_errors += str(dut.rx_frame_error.value) == "1"
            self.overruns += str(dut.rx_overrun_error.value) == "1"


async def decode_tx_byte(dut):
    """Wait for a start bit on txd and sample each bit in its middle."""
    bc = bit_cycles()
    while str(dut.txd.value) != "0":
        await RisingEdge(dut.clk)
    await Timer(bc // 2 * CLK_PERIOD_NS, unit="ns")  # middle of the start bit
    assert str(dut.txd.value) == "0", "start bit too short"
    bits = []
    for _ in range(9):
        await Timer(bc * CLK_PERIOD_NS, unit="ns")
        bits.append(int(dut.txd.value))
    assert bits[8] == 1, "missing stop bit"
    return sum(b << i for i, b in enumerate(bits[:8]))


async def tx_send(dut, data):
    for byte in data:
        dut.s_axis_tdata.value = byte
        dut.s_axis_tvalid.value = 1
        await RisingEdge(dut.clk)
        while str(dut.s_axis_tready.value) != "1":
            await RisingEdge(dut.clk)
    dut.s_axis_tvalid.value = 0


@cocotb.test()
async def test_rx(dut):
    await setup(dut)
    rx = RxCollector(dut)
    data = [0x00, 0xFF, 0x55, 0xAA, 0x80, 0x01] + [random.Random(1).randrange(256) for _ in range(30)]
    for byte in data:
        await uart_send_byte(dut.rxd, byte, bit_cycles(), dut.clk)
    await Timer(bit_cycles() * 2 * CLK_PERIOD_NS, unit="ns")
    assert rx.bytes == data, f"received {rx.bytes}"
    assert rx.frame_errors == 0 and rx.overruns == 0


@cocotb.test()
async def test_tx(dut):
    await setup(dut)
    data = [0x00, 0xFF, 0x3C, 0x81] + [random.Random(2).randrange(256) for _ in range(12)]
    sender = cocotb.start_soon(tx_send(dut, data))
    got = [await decode_tx_byte(dut) for _ in data]
    await sender
    assert got == data, f"txd carried {got}"


@cocotb.test()
async def test_loopback(dut):
    await setup(dut)
    rx = RxCollector(dut)

    async def wire():
        while True:
            await RisingEdge(dut.clk)
            dut.rxd.value = dut.txd.value

    cocotb.start_soon(wire())
    data = [random.Random(3).randrange(256) for _ in range(20)]
    await tx_send(dut, data)
    await Timer(bit_cycles() * 10 * 3 * CLK_PERIOD_NS, unit="ns")
    assert rx.bytes == data, f"loopback returned {rx.bytes}"
    assert rx.frame_errors == 0 and rx.overruns == 0


@cocotb.test()
async def test_frame_error(dut):
    await setup(dut)
    rx = RxCollector(dut)
    await uart_send_byte(dut.rxd, 0x5A, bit_cycles(), dut.clk, stop_bit=0)
    await Timer(bit_cycles() * 2 * CLK_PERIOD_NS, unit="ns")
    assert rx.frame_errors == 1, f"{rx.frame_errors} frame error pulses"
    assert rx.bytes == [], "a byte with a bad stop bit was delivered"
    await uart_send_byte(dut.rxd, 0x5A, bit_cycles(), dut.clk)  # recovers on the next good byte
    await Timer(bit_cycles() * 2 * CLK_PERIOD_NS, unit="ns")
    assert rx.bytes == [0x5A]


@cocotb.test()
async def test_overrun(dut):
    await setup(dut)
    dut.m_axis_tready.value = 0
    rx = RxCollector(dut)
    await uart_send_byte(dut.rxd, 0x11, bit_cycles(), dut.clk)
    await uart_send_byte(dut.rxd, 0x22, bit_cycles(), dut.clk)
    await Timer(bit_cycles() * 2 * CLK_PERIOD_NS, unit="ns")
    assert rx.overruns == 1, f"{rx.overruns} overrun pulses"
    dut.m_axis_tready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    assert rx.bytes == [0x22], f"after the overrun the register holds {rx.bytes}"


@pytest.mark.parametrize("prescale", [1, 4])
def test_uart(prescale):
    run_cocotb("uart", ["uart.v", "uart_rx.v", "uart_tx.v"], "test_uart",
               {}, tag=f"_p{prescale}", extra_env={"PARAM_prescale": str(prescale)})
