#!/usr/bin/env python3
"""
================================================================================
 ProTENS-V (V2.0) — Micro-ISA Assembler  (asm.py)
================================================================================
 Converts human-readable assembly (.asm) into the 32-bit hexadecimal machine
 code (.hex) that shared_instruction_ram.v loads with $readmemh.

 Instruction Word Format (32 bits):
   [31:26]  Opcode         (6 bits — from accelerator_pkg.vh)
   [25:22]  rd             (4-bit destination register / context / shift LSBs)
   [21:18]  rs1            (4-bit source register 1)
   [17:0]   Immediate      (18 bits — format depends on opcode class)

 V2 changes from V1:
   * PROG_SLOT_SIZE  = 2048  (was 256)
   * MODEL_SLOTS     = 1     (was 4)
   * QUANT_CONFIG    : 5-bit shift  →  {imm[17], rd[3:0]}
   * SYS_DRAIN flags : bit 17=AGU, 16=publish, 15=toggle, 14=residual

 Usage:
   python asm.py program.asm -o program.hex
================================================================================
"""

import argparse
import re
import sys

# ---------- Program-memory geometry (must match accelerator_pkg.vh) ----------
INSTR_W         = 32
PROG_SLOT_SIZE  = 2048          # V2: increased from 256
MODEL_SLOTS     = 1             # V2: single slot
PROGRAM_MEM_DEPTH = PROG_SLOT_SIZE * MODEL_SLOTS

# ---------- Opcode map (must stay in sync with accelerator_pkg.vh) -----------
OPCODES = {
    "NOP": 0x00, "HALT": 0x01, "LOAD": 0x02, "STORE": 0x03,
    "MOVI": 0x04, "MOV": 0x05, "ADD": 0x06, "SUB": 0x07,
    "MUL": 0x08, "MAC": 0x09, "CMP": 0x0A, "MIN": 0x0B,
    "MAX": 0x0C, "AND": 0x0D, "OR": 0x0E, "XOR": 0x0F,
    "SHIFT": 0x10, "ZERO": 0x11, "NEG": 0x12, "ABS": 0x13,
    "BRANCH": 0x14, "JUMP": 0x15, "LOOP": 0x16,
    "SET_PRECISION": 0x17,
    "SYS_CLEAR": 0x18,
    "SYS_LOAD": 0x19, "SYS_LOAD_AGU": 0x19,
    "SYS_START": 0x1A,
    "SYS_DRAIN": 0x1B, "SYS_DRAIN_AGU": 0x1B,
    "REDUCE_SUM": 0x1C, "REDUCE_MIN": 0x1D, "REDUCE_MAX": 0x1E,
    "RNG_NEXT": 0x1F, "MASK_SET": 0x20,
    "AGU_CONFIG": 0x21, "AGU_ADV": 0x22, "LOAD_OUT": 0x23,
    "ARGMAX": 0x24, "QUANT_CONFIG": 0x25, "AGU_CFG2": 0x26,
}

# ---------- Operand-shape classes -------
R_TYPE    = {"ADD", "SUB", "MUL", "MAC", "CMP", "MIN", "MAX", "AND", "OR", "XOR"}
R_UNARY   = {"MOV", "NEG", "ABS"}
R_NOARG   = {"ZERO"}
I_TYPE    = {"MOVI", "LOAD", "STORE", "LOAD_OUT"}
NO_OPERAND= {"NOP", "HALT", "SYS_START"}
IMM_ONLY  = {"JUMP", "SET_PRECISION", "SYS_CLEAR", "SYS_DRAIN", "SYS_DRAIN_AGU", "MASK_SET"}
RD_ONLY   = {"RNG_NEXT"}
RD_RS1    = {"REDUCE_SUM", "REDUCE_MIN", "REDUCE_MAX", "ARGMAX"}
BRANCH_T  = {"BRANCH", "LOOP"}

# SYS_LOAD field positions
SYSLOAD_BASE_LSB,  SYSLOAD_BASE_BITS  = 0, 10
SYSLOAD_K_LSB,     SYSLOAD_K_BITS     = 10, 4

# ======================================================================
class AsmError(Exception):
    pass

def reg(tok, lineno):
    m = re.fullmatch(r"[rR](\d+)", tok.strip())
    if not m:
        raise AsmError("line %d: expected register (r0..r15), got %r" % (lineno, tok))
    n = int(m.group(1))
    if not 0 <= n <= 15:
        raise AsmError("line %d: register %d out of range 0-15" % (lineno, n))
    return n

def imm(tok, lineno, bits=18, signed=True):
    tok = tok.strip()
    try:
        v = int(tok, 0)
    except ValueError:
        raise AsmError("line %d: expected integer, got %r" % (lineno, tok))
    lo = -(1 << (bits - 1)) if signed else 0
    hi = (1 << bits) - 1 if not signed else (1 << (bits - 1)) - 1
    if not lo <= v <= hi:
        raise AsmError("line %d: immediate %d does not fit in %d bits (%s)"
                       % (lineno, v, bits, "signed" if signed else "unsigned"))
    return v & ((1 << bits) - 1)

def encode(op, rd=0, rs1=0, rs2=0, imm18=None, shamt=0, shift_dir=0):
    word = (OPCODES[op] & 0x3F) << 26
    word |= (rd  & 0xF) << 22
    word |= (rs1 & 0xF) << 18
    if imm18 is not None:
        word |= imm18 & 0x3FFFF
    else:
        word |= (rs2 & 0xF) << 14
        word |= (shamt & 0x1F) << 9
        word |= (shift_dir & 1) << 8
    return word & 0xFFFFFFFF

def strip_comment(line):
    for marker in (";", "#", "//"):
        idx = line.find(marker)
        if idx >= 0:
            line = line[:idx]
    return line.strip()

# ======================================================================
def assemble(text):
    """Two-pass assembler: collect labels, then encode."""
    raw = []
    slot, offset = 0, 0

    # ---- Pass 1: collect labels ------------------------------------------
    labels = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        line = strip_comment(line)
        if not line:
            continue
        # Extract any leading labels  (label: ...)
        while True:
            m = re.match(r"([A-Za-z_]\w*)\s*:\s*", line)
            if not m:
                break
            labels[m.group(1)] = slot * PROG_SLOT_SIZE + offset
            line = line[m.end():].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        mnem  = parts[0].upper()
        rest  = parts[1] if len(parts) > 1 else ""
        if mnem == ".SLOT":
            slot = int(rest, 0)
            if not 0 <= slot < MODEL_SLOTS:
                raise AsmError("line %d: slot %d out of range 0..%d"
                               % (lineno, slot, MODEL_SLOTS - 1))
            offset = 0
            continue
        if mnem == ".ORG":
            offset = int(rest, 0)
            continue
        raw.append((lineno, slot, offset, mnem, rest))
        offset += 1
        if offset > PROG_SLOT_SIZE:
            raise AsmError("line %d: slot %d overflows %d instructions"
                           % (lineno, slot, PROG_SLOT_SIZE))

    # ---- Pass 2: encode -------------------------------------------------
    image = [0] * PROGRAM_MEM_DEPTH
    used  = set()

    for lineno, slot, offset, mnem, rest in raw:
        if mnem not in OPCODES:
            raise AsmError("line %d: unknown mnemonic %r" % (lineno, mnem))
        args = [a for a in rest.split(",") if a.strip() != ""]

        def need(n):
            if len(args) != n:
                raise AsmError("line %d: %s needs %d operand(s), got %d"
                               % (lineno, mnem, n, len(args)))

        # --- No operands ---
        if mnem in NO_OPERAND:
            need(0)
            word = encode(mnem)

        # --- R-type (3 regs) ---
        elif mnem in R_TYPE:
            need(3)
            word = encode(mnem, rd=reg(args[0], lineno),
                          rs1=reg(args[1], lineno), rs2=reg(args[2], lineno))

        # --- R-unary (2 regs) ---
        elif mnem in R_UNARY:
            need(2)
            word = encode(mnem, rd=reg(args[0], lineno), rs1=reg(args[1], lineno))

        # --- R-noarg (1 reg) ---
        elif mnem in R_NOARG:
            need(1)
            word = encode(mnem, rd=reg(args[0], lineno))

        # --- SHIFT rd, rs1, amount ---
        elif mnem == "SHIFT":
            need(3)
            amt = int(args[2], 0)
            word = encode(mnem, rd=reg(args[0], lineno), rs1=reg(args[1], lineno),
                          shamt=abs(amt), shift_dir=0 if amt >= 0 else 1)

        # --- I-type (rd, imm) ---
        elif mnem in I_TYPE:
            need(2)
            word = encode(mnem, rd=reg(args[0], lineno),
                          imm18=imm(args[1], lineno))

        # --- rd-only ---
        elif mnem in RD_ONLY:
            need(1)
            word = encode(mnem, rd=reg(args[0], lineno))

        # --- rd, rs1 (REDUCE, ARGMAX) ---
        elif mnem in RD_RS1:
            need(2)
            word = encode(mnem, rd=reg(args[0], lineno), rs1=reg(args[1], lineno))

        # --- AGU_CONFIG ctx, base_reg, stride_reg, count ---
        elif mnem == "AGU_CONFIG":
            need(4)
            ctx        = imm(args[0], lineno, bits=4, signed=False)
            base_reg   = reg(args[1], lineno)
            stride_reg = reg(args[2], lineno)
            count      = imm(args[3], lineno, bits=14, signed=False)
            word = encode(mnem, rd=ctx, rs1=base_reg, rs2=stride_reg, imm18=count)
            word &= ~(0xF << 14)
            word |= (stride_reg & 0xF) << 14

        # --- AGU_CFG2 ctx, rowadv_reg, rowlen ---
        elif mnem == "AGU_CFG2":
            need(3)
            ctx        = imm(args[0], lineno, bits=4, signed=False)
            rowadv_reg = reg(args[1], lineno)
            rowlen     = imm(args[2], lineno, bits=14, signed=False)
            word = encode(mnem, rd=ctx, rs1=rowadv_reg, imm18=rowlen)

        # --- AGU_ADV ctx ---
        elif mnem == "AGU_ADV":
            need(1)
            word = encode(mnem, rd=imm(args[0], lineno, bits=4, signed=False))

        # --- SYS_LOAD / SYS_LOAD_AGU  base [, K] ---
        elif mnem in ("SYS_LOAD", "SYS_LOAD_AGU"):
            if len(args) not in (1, 2):
                raise AsmError("line %d: %s takes base[, K]" % (lineno, mnem))
            base = imm(args[0], lineno, bits=SYSLOAD_BASE_BITS, signed=False)
            k    = imm(args[1], lineno, bits=SYSLOAD_K_BITS, signed=False) \
                   if len(args) == 2 else 0
            word = encode(mnem, imm18=(k << SYSLOAD_K_LSB) | (base << SYSLOAD_BASE_LSB))
            if mnem == "SYS_LOAD_AGU":
                word |= (1 << 17)

        # --- SYS_DRAIN / SYS_DRAIN_AGU / SYS_CLEAR / MASK_SET / JUMP / SET_PRECISION ---
        elif mnem in IMM_ONLY:
            need(1)
            tok = args[0].strip()
            if re.fullmatch(r"[A-Za-z_]\w*", tok):
                if tok not in labels:
                    raise AsmError("line %d: undefined label %r" % (lineno, tok))
                value = labels[tok]
            else:
                value = imm(tok, lineno, bits=18, signed=False)
            if mnem == "JUMP":
                slot_start = slot * PROG_SLOT_SIZE
                slot_end   = slot_start + PROG_SLOT_SIZE
                target = labels[tok] if tok in labels else value
                if not (slot_start <= target < slot_end):
                    raise AsmError("line %d: jump target %d outside slot %d [%d,%d)"
                                   % (lineno, target, slot, slot_start, slot_end))
            word = encode(mnem, imm18=value)
            if mnem == "SYS_DRAIN_AGU":
                word |= (1 << 17)

        # --- BRANCH / LOOP ---
        elif mnem in BRANCH_T:
            need(2 if mnem == "LOOP" else 1)
            if mnem == "LOOP":
                counter = reg(args[0], lineno)
                tok     = args[1].strip()
            else:
                counter = 0
                tok     = args[0].strip()
            if tok not in labels:
                raise AsmError("line %d: undefined label %r" % (lineno, tok))
            slot_start = slot * PROG_SLOT_SIZE
            slot_end   = slot_start + PROG_SLOT_SIZE
            target = labels[tok]
            if not (slot_start <= target < slot_end):
                raise AsmError("line %d: branch target %d outside slot %d [%d,%d)"
                               % (lineno, target, slot, slot_start, slot_end))
            word = encode(mnem, rs1=counter, imm18=labels[tok])
            if mnem == "LOOP":
                word |= (counter & 0xF) << 18

        # --- QUANT_CONFIG shift, M0, relu ---
        # V2 encoding:  rd = shift[3:0],  imm[17] = shift[4]
        #               imm[15:0] = M0 (unsigned 16-bit)
        #               imm[16]   = relu enable
        elif mnem == "QUANT_CONFIG":
            need(3)
            shift_val = imm(args[0], lineno, bits=5, signed=False)
            mult_val  = imm(args[1], lineno, bits=16, signed=True)
            relu_val  = imm(args[2], lineno, bits=1, signed=False)

            shift_rd   = shift_val & 0xF           # lower 4 bits → rd field
            shift_bit4 = (shift_val >> 4) & 1       # 5th bit     → imm[17]
            imm18_val  = (shift_bit4 << 17) | (relu_val << 16) | (mult_val & 0xFFFF)
            word = encode(mnem, rd=shift_rd, imm18=imm18_val)

        else:
            raise AsmError("line %d: no encoding rule for %s" % (lineno, mnem))

        # ---- Store into image ----
        addr = slot * PROG_SLOT_SIZE + offset
        if addr in used:
            raise AsmError("line %d: address %d written twice (check .org)" % (lineno, addr))
        used.add(addr)
        image[addr] = word

    return image


# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="ProTENS-V V2 assembler")
    ap.add_argument("source", help="Assembly source file (.asm)")
    ap.add_argument("-o", "--output", required=True, help="Output hex file (.hex)")
    args = ap.parse_args()

    with open(args.source) as fh:
        text = fh.read()
    try:
        image = assemble(text)
    except AsmError as err:
        sys.stderr.write("ASM ERROR: %s\n" % err)
        return 1

    with open(args.output, "w") as fh:
        for word in image:
            fh.write("%08x\n" % word)

    used = sum(1 for w in image if w != 0)
    sys.stderr.write("wrote %s (%d / %d instructions used)\n"
                     % (args.output, used, len(image)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
