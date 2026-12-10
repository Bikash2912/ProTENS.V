#!/usr/bin/env python3
"""
protensv_driver.py - ProTENS-V V3 host driver (PYNQ-Z2).

Register map taken from rtl/protensv_axi_wrapper.v (V3). NOTE: the wrapper is the
source of truth; the V2 architecture guide lists CYCLES/RESULT swapped (0x10/0x0C).

    0x0000 CTRL      bit0 start (pulse), bit1 soft reset
    0x0004 STATUS    bit0 done_latched (write 1 to clear), bit1 busy, bit2 done_live
    0x0008 CLASS_ID  0x000C CYCLES   0x0010 RESULT (signed winning score)
    0x0018 VERSION   0x00030000      0x001C CAPS 0xAC710003
    0x0028 CORE_SEL  (weight window target core)
    0x002C V3_MODE   bit0 wide, bit1 argmin_force, [7:4] num_classes (0 => 10)
    0x0030.. LOGIT_0..9 (sign-extended INT8)
    0x005C BANK_CTRL R: bit0 READ bank (= bank holding the final output), bit1 pool, bit2 argmin
    0x3000 program RAM (<=1024 instr)   0x4000 weights (per CORE_SEL)   0x8000 bias (core*0x400)
    0xC000 V2 alias (1024 rows)         0x1_0000 V3 64 KiB activation window, 4096 rows

Block-design address range for the IP MUST be 128 KiB.

    drv = ProTENSV(base=0x4000_0000)            # on the board
    drv.load_model(prog="prog.hex", weights=[...4 files...], bias=[...4 files...], meta="prog.json")
    out = drv.run(image_rows)                   # one call, no host round trips
"""
import time

REG_CTRL, REG_STATUS, REG_CLASS, REG_CYCLES, REG_RESULT = 0x00, 0x04, 0x08, 0x0C, 0x10
REG_VERSION, REG_CAPS, REG_CORE_SEL, REG_V3_MODE, REG_BANK = 0x18, 0x1C, 0x28, 0x2C, 0x5C
REG_LOGIT0 = 0x30
PROG_BASE, WGT_BASE, BIAS_BASE = 0x3000, 0x4000, 0x8000
ACT_V2_BASE, ACT_V3_BASE = 0xC000, 0x1_0000
CAPS_V3 = 0xAC710003
ACT_BANK_ROWS = 2048
MAP_BYTES = 0x2_0000


class ProTENSVError(RuntimeError):
    pass


# --------------------------------------------------------------------- helpers
def pack_row(lanes):
    """16 signed/unsigned INT8 lanes -> 128-bit int, lane 0 in the LOW byte."""
    assert len(lanes) <= 16
    v = 0
    for i, x in enumerate(lanes):
        v |= (int(x) & 0xFF) << (8 * i)
    return v


def unpack_row(v):
    return [((v >> (8 * i)) & 0xFF) - (256 if (v >> (8 * i)) & 0x80 else 0) for i in range(16)]


def image_to_rows(img):
    """HxW (or HxWxC<=16) INT8 image -> list of 128-bit rows in raster order
    (one pixel per row, channels in lanes)."""
    rows = []
    for r in img:
        for px in r:
            rows.append(pack_row(px if hasattr(px, "__len__") else [px]))
    return rows


def read_hex_rows(path):
    """one 128-bit row per line (32 hex digits, lane 0 in the low byte)."""
    return [int(l.strip(), 16) for l in open(path) if l.strip() and not l.lstrip().startswith("//")]


def read_hex_words(path):
    return [int(l.strip(), 16) for l in open(path) if l.strip() and not l.lstrip().startswith("//")]


class _Mmio:
    """thin wrapper so tests can inject a fake device"""
    def __init__(self, base, length=MAP_BYTES):
        from pynq import MMIO          # only available on the board
        self._m = MMIO(base, length)

    def read(self, off):
        return self._m.read(off)

    def write(self, off, val):
        self._m.write(off, val & 0xFFFFFFFF)


class ProTENSV:
    def __init__(self, base=0x4000_0000, mmio=None, check_caps=True):
        self.io = mmio if mmio is not None else _Mmio(base)
        self.wide = False
        if check_caps:
            self.probe()

    # ---- identification ---------------------------------------------------
    def probe(self):
        caps, ver = self.io.read(REG_CAPS), self.io.read(REG_VERSION)
        if caps != CAPS_V3:
            raise ProTENSVError(f"CAPS=0x{caps:08X}, expected 0x{CAPS_V3:08X}: wrong bitstream, or the "
                                "block-design address range is still 64 KiB (needs 128 KiB)")
        return ver

    # ---- control ----------------------------------------------------------
    def soft_reset(self):
        self.io.write(REG_CTRL, 2)
        time.sleep(1e-4)

    def set_mode(self, wide=False, argmin=False, num_classes=0):
        if not 0 <= num_classes <= 15:
            raise ValueError("num_classes 0..15 (0 means 10)")
        self.wide = bool(wide)
        self.io.write(REG_V3_MODE, int(wide) | int(argmin) << 1 | num_classes << 4)

    @property
    def busy(self):
        return bool(self.io.read(REG_STATUS) & 2)

    # ---- bulk writers (128-bit rows as 4 words, commit on word 3) ----------
    def _write_row(self, addr, v):
        for w in range(4):
            self.io.write(addr + 4 * w, (v >> (32 * w)) & 0xFFFFFFFF)

    def _read_row(self, addr):
        return sum(self.io.read(addr + 4 * w) << (32 * w) for w in range(4))

    def load_program(self, words):
        if len(words) > 1024:
            raise ProTENSVError("program > 1024 instructions: AXI program window is 0x3000-0x3FFF")
        for i, w in enumerate(words):
            self.io.write(PROG_BASE + 4 * i, w)

    def load_weights(self, core, rows):
        if not 0 <= core < 4 or len(rows) > 1024:
            raise ValueError("core 0..3, <=1024 rows")
        self.io.write(REG_CORE_SEL, core)
        for r, v in enumerate(rows):
            self._write_row(WGT_BASE + 16 * r, v)

    def load_bias(self, core, beats):
        """beats: 128-bit beats; four consecutive beats form one 512-bit bias row (16 x INT32)."""
        if not 0 <= core < 4 or len(beats) > 64:
            raise ValueError("core 0..3, <=64 beats (BIAS_DEPTH 32 rows x 4)")
        for b, v in enumerate(beats):
            self._write_row(BIAS_BASE + core * 0x400 + 16 * b, v)

    def load_model(self, prog, weights, bias, meta=None):
        """prog: hex path or word list. weights/bias: 4 paths or 4 row lists. meta: json written by the assembler."""
        import json
        words = read_hex_words(prog) if isinstance(prog, str) else prog
        m = json.load(open(meta)) if isinstance(meta, str) else (meta or {})
        self.soft_reset()
        self.set_mode(m.get("v3_wide", False), m.get("argmin_force", False), m.get("num_classes", 0))
        self.load_program(words)
        for c in range(4):
            self.load_weights(c, read_hex_rows(weights[c]) if isinstance(weights[c], str) else weights[c])
            self.load_bias(c, read_hex_rows(bias[c]) if isinstance(bias[c], str) else bias[c])

    # ---- activation RAM ----------------------------------------------------
    def _act_addr(self, bank, row):
        """raw physical row = {bank, offset[10:0]}; same window serves V2-compat (rows 0..511)."""
        if not (0 <= row < ACT_BANK_ROWS and bank in (0, 1)):
            raise ValueError("bank 0/1, row offset 0..2047")
        return ACT_V3_BASE + 16 * (bank * ACT_BANK_ROWS + row)

    def write_act(self, rows, bank=0, base=0):
        assert not self.busy, "activation RAM host window is idle-only"
        for i, v in enumerate(rows):
            self._write_row(self._act_addr(bank, base + i), v)

    def read_act(self, n, bank=0, base=0):
        assert not self.busy, "activation RAM host window is idle-only"
        return [self._read_row(self._act_addr(bank, base + i)) for i in range(n)]

    # ---- inference -----------------------------------------------------------
    def bank_state(self):
        return self.io.read(REG_BANK) & 1

    def start(self):
        self.io.write(REG_STATUS, 1)             # clear stale done
        self.io.write(REG_CTRL, 1)

    def wait(self, timeout=5.0, poll=1e-4):
        t0 = time.time()
        while not (self.io.read(REG_STATUS) & 1):
            if time.time() - t0 > timeout:
                raise ProTENSVError("timeout waiting for done")
            time.sleep(poll)

    def results(self, n_logits=10):
        s = lambda v: v - (1 << 32) if v >> 31 else v
        return dict(class_id=self.io.read(REG_CLASS),
                    score=s(self.io.read(REG_RESULT)),
                    cycles=self.io.read(REG_CYCLES),
                    logits=[s(self.io.read(REG_LOGIT0 + 4 * i)) for i in range(n_logits)],
                    out_bank=self.bank_state())

    def run(self, image_rows, n_logits=10, read_out_rows=0, timeout=5.0):
        """Single call: stage input in bank 0 (the READ bank at start), run, return results.
        read_out_rows > 0 also returns that many rows of the final output bank."""
        self.write_act(image_rows, bank=0, base=0)
        self.start()
        self.wait(timeout)
        r = self.results(n_logits)
        if read_out_rows:
            r["out_rows"] = self.read_act(read_out_rows, bank=r["out_bank"], base=0)
        return r

    def run_batch(self, images, **kw):
        return [self.run(img, **kw) for img in images]
