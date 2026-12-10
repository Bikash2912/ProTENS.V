#!/usr/bin/env python3
"""
protensv_asm.py - ProTENS-V V3 assembler / disassembler.

Encodings are taken from rtl/accelerator_pkg.vh and rtl/decoder.v (V3 drop):
  [31:26] opcode  [25:22] rd  [21:18] rs1  [17:14] rs2  [13:9] shamt  [8] dir
  [17:0]  imm18 (I/B/S/P-type payload, overlaps rs2/shamt/dir)

Usage:
  python protensv_asm.py prog.s -o prog.hex [--json prog.json] [--list prog.lst]
  python protensv_asm.py --disasm prog.hex
  python protensv_asm.py --selftest

Source syntax (one instruction per line, ';' '#' or '//' start a comment):
  label:                     .equ NAME, value
  .v3_mode wide|compat       -> metadata (driver sets V3_MODE.bit0)
  .num_classes N             -> metadata (V3_MODE[7:4], 0 means 10)
  .argmin                    -> metadata (V3_MODE.bit1, force ArgMin)

  R-type : ADD|SUB|MUL|MAC|CMP|MIN|MAX|AND|OR|XOR rd, rs1, rs2
           MOV|NEG|ABS rd, rs1      ZERO rd      MOVI rd, imm
           SHIFT rd, rs1, shamt, L|R
  Memory : LOAD|LOAD_OUT|STORE rd, imm            (address = imm only, as in RTL)
  Control: BRANCH label (taken when flag_any_eq)  JUMP label
           LOOP rs1, label                        HALT  NOP
  System : SET_PRECISION mode      MASK_SET mask
           SYS_CLEAR [bias_row]    SYS_START
           SYS_LOAD base [,k=N] [,gather] [,agu]
           SYS_DRAIN offset [,agu] [,publish] [,toggle] [,residual] [,argmin]
  Reduce : REDUCE_SUM|REDUCE_MIN|REDUCE_MAX|ARGMAX|ARGMIN rd, rs1
           RNG_NEXT rd
  AGU    : AGU_CONFIG ctx, rs1, rs2, count   AGU_ADV ctx   AGU_CFG2 ctx, rs1, row_len
  Quant  : QUANT_CONFIG m0, shift [,relu]
  Conv   : CONV_CONFIG stride=S pad=P in=I out=O quarters=Q [mode=3x3|1x1|dw] [m4=1]
           (quarters 1/2/4 -> field 0/1/3; omitting mode emits rd=0 = V2 behaviour;
            m4=1 sets rd[2]: each tile = 4 consecutive output pixels, one per PE row;
            AGU_ADV 2 then steps 4 pixels, AGU ctx 2 stride must be 4, tile count = ceil(N/4))
  V3     : POOL_CONFIG w=W [enable=1] [base=B]
           GAP_SCALE n=N | m0=M0      stage the average multiplier (n=N -> M0=round(65536/N), 2<=N<=1023)
           GAP_CONFIG n=N base=B [enable=1]   streaming Global Average Pool on the write path;
                                      must follow GAP_SCALE; raw drains are dropped, one row is written at B
                                      (all drains of the layer, no RESIDUAL; GAP wins over POOL)
"""
import argparse, json, re, sys

OPS = dict(NOP=0x00, HALT=0x01, LOAD=0x02, STORE=0x03, MOVI=0x04, MOV=0x05,
           ADD=0x06, SUB=0x07, MUL=0x08, MAC=0x09, CMP=0x0A, MIN=0x0B,
           MAX=0x0C, AND=0x0D, OR=0x0E, XOR=0x0F, SHIFT=0x10, ZERO=0x11,
           NEG=0x12, ABS=0x13, BRANCH=0x14, JUMP=0x15, LOOP=0x16,
           SET_PRECISION=0x17, SYS_CLEAR=0x18, SYS_LOAD=0x19, SYS_START=0x1A,
           SYS_DRAIN=0x1B, REDUCE_SUM=0x1C, REDUCE_MIN=0x1D, REDUCE_MAX=0x1E,
           RNG_NEXT=0x1F, MASK_SET=0x20, AGU_CONFIG=0x21, AGU_ADV=0x22,
           LOAD_OUT=0x23, ARGMAX=0x24, QUANT_CONFIG=0x25, AGU_CFG2=0x26,
           CONV_CONFIG=0x27, ARGMIN=0x28, POOL_CONFIG=0x29, GAP_SCALE=0x2A,
           GAP_CONFIG=0x2B)
NAMES = {v: k for k, v in OPS.items()}

R3 = {"ADD", "SUB", "MUL", "MAC", "CMP", "MIN", "MAX", "AND", "OR", "XOR"}
R2 = {"MOV", "NEG", "ABS", "REDUCE_SUM", "REDUCE_MIN", "REDUCE_MAX", "ARGMAX", "ARGMIN"}
MODES = {"3x3": 0, "1x1": 1, "dw": 2, "depthwise": 2}
QUARTERS = {1: 0, 2: 1, 4: 3}
PE_REGS = 8           # PE_REG_DEPTH: only r0..r7 exist in hardware
MAX_INSTR = 1024      # AXI program window 0x3000-0x3FFF (10-bit address)


class AsmError(Exception):
    pass


def _int(tok, equ):
    tok = tok.strip()
    if tok in equ:
        return equ[tok]
    try:
        return int(tok, 0)
    except ValueError:
        raise AsmError(f"bad number/symbol '{tok}'")


def _reg(tok):
    m = re.fullmatch(r"[rR](\d+)", tok.strip())
    if not m:
        raise AsmError(f"expected register, got '{tok}'")
    n = int(m.group(1))
    if n > 15:
        raise AsmError(f"register {tok} out of ISA range (0..15)")
    return n


def _imm(v, bits=18, signed=True):
    lo = -(1 << (bits - 1)) if signed else 0
    hi = (1 << bits) - 1
    if not lo <= v <= hi:
        raise AsmError(f"immediate {v} does not fit in {bits} bits")
    return v & ((1 << bits) - 1)


def _kw(args, equ):
    """parse key=value / bare-flag operand list"""
    kv, flags, pos = {}, set(), []
    for a in args:
        a = a.strip()
        if not a:
            continue
        if "=" in a:
            k, v = a.split("=", 1)
            kv[k.strip().lower()] = v.strip()
        elif re.fullmatch(r"[A-Za-z_]+", a) and a not in equ:
            flags.add(a.lower())
        else:
            pos.append(a)
    return kv, flags, pos


def enc(op, rd=0, rs1=0, rs2=0, imm=None, shamt=0, sdir=0):
    w = OPS[op] << 26 | (rd & 15) << 22 | (rs1 & 15) << 18
    if imm is not None:
        w |= imm & 0x3FFFF
    else:
        w |= (rs2 & 15) << 14 | (shamt & 31) << 9 | (sdir & 1) << 8
    return w


def assemble(text):
    """returns (words, meta, listing)"""
    equ, labels, meta = {}, {}, {"v3_wide": False, "num_classes": 0, "argmin_force": False}
    lines = []
    for ln, raw in enumerate(text.splitlines(), 1):
        s = re.split(r"//|;|#", raw)[0].strip()
        if not s:
            continue
        while True:                      # leading labels
            m = re.match(r"([A-Za-z_]\w*)\s*:\s*(.*)", s)
            if not m:
                break
            labels[m.group(1)] = sum(1 for l in lines if not l[1].startswith("."))
            s = m.group(2)
        if s:
            lines.append((ln, s))
    # pass 0: directives (.equ must precede use)
    prog = []
    for ln, s in lines:
        if s.startswith("."):
            parts = s.split(None, 1)
            d, rest = parts[0].lower(), (parts[1] if len(parts) > 1 else "")
            try:
                if d == ".equ":
                    n, v = [x.strip() for x in rest.split(",", 1)]
                    equ[n] = _int(v, equ)
                elif d == ".v3_mode":
                    meta["v3_wide"] = rest.strip().lower() == "wide"
                elif d == ".num_classes":
                    n = _int(rest, equ)
                    if not 0 <= n <= 15:
                        raise AsmError("num_classes must be 0..15")
                    meta["num_classes"] = n
                elif d == ".argmin":
                    meta["argmin_force"] = True
                else:
                    raise AsmError(f"unknown directive {d}")
            except AsmError as e:
                raise AsmError(f"line {ln}: {e}")
        else:
            prog.append((ln, s))
    words, lst = [], []
    for ln, s in prog:
        try:
            w = _encode(s, labels, equ)
        except AsmError as e:
            raise AsmError(f"line {ln}: {e}  [{s}]")
        words.append(w)
        lst.append(f"{len(words) - 1:04d}: {w:08X}  {s}")
    if len(words) > MAX_INSTR:
        sys.stderr.write(f"warning: {len(words)} instructions > {MAX_INSTR} "
                         "(AXI program window 0x3000-0x3FFF holds 1024)\n")
    meta["n_instr"] = len(words)
    return words, meta, lst


def _encode(s, labels, equ):
    mn, _, rest = s.partition(" ")
    mn = mn.upper()
    if mn not in OPS:
        raise AsmError(f"unknown mnemonic {mn}")
    a = [x for x in re.split(r"\s*,\s*|\s+(?=\w+=)", rest.strip()) if x != ""]
    N = len(a)

    def need(n):
        if N != n:
            raise AsmError(f"{mn} takes {n} operands, got {N}")

    def target(tok):
        if tok in labels:
            return labels[tok]
        return _int(tok, equ)

    if mn in ("NOP", "HALT", "SYS_START"):
        need(0); return enc(mn, imm=0)
    if mn in R3:
        need(3); return enc(mn, _reg(a[0]), _reg(a[1]), _reg(a[2]))
    if mn in R2:
        need(2); return enc(mn, _reg(a[0]), _reg(a[1]), 0)
    if mn in ("ZERO", "RNG_NEXT"):
        need(1); return enc(mn, _reg(a[0]), imm=0)
    if mn == "MOVI":
        need(2); return enc(mn, _reg(a[0]), imm=_imm(_int(a[1], equ)))
    if mn == "SHIFT":
        if N not in (3, 4):
            raise AsmError("SHIFT rd, rs1, shamt[, L|R]")
        d = 1 if (N == 4 and a[3].upper() == "R") else 0
        sh = _int(a[2], equ)
        if not 0 <= sh < 32:
            raise AsmError("shamt 0..31")
        return enc(mn, _reg(a[0]), _reg(a[1]), 0, shamt=sh, sdir=d)
    if mn in ("LOAD", "LOAD_OUT", "STORE"):
        need(2); return enc(mn, _reg(a[0]), imm=_imm(_int(a[1], equ), 18, False))
    if mn in ("BRANCH", "JUMP"):
        need(1); return enc(mn, imm=_imm(target(a[0]), 18, False))
    if mn == "LOOP":
        need(2); return enc(mn, 0, _reg(a[0]), imm=_imm(target(a[1]), 18, False))
    if mn in ("SET_PRECISION", "MASK_SET"):
        need(1); return enc(mn, imm=_imm(_int(a[0], equ), 18, False))
    if mn == "SYS_CLEAR":
        return enc(mn, imm=_imm(_int(a[0], equ), 18, False) if N else 0)
    if mn == "SYS_LOAD":
        kv, fl, pos = _kw(a, equ)
        base = _int(pos[0], equ) if pos else 0
        k = _int(kv.get("k", "4"), equ)
        if not 0 <= base < 1024:
            raise AsmError("SYS_LOAD base is a 10-bit field (0..1023); use 'agu' for rows >= 1024")
        if not 1 <= k <= 15 and k != 16:
            raise AsmError("k must be 1..15 (0/16 -> 4 per RTL; use 4)")
        imm = base | (k & 15) << 10
        if "gather" in fl: imm |= 1 << 14
        if "agu" in fl:    imm |= 1 << 17
        return enc(mn, imm=imm)
    if mn == "SYS_DRAIN":
        kv, fl, pos = _kw(a, equ)
        off = _int(pos[0], equ) if pos else 0
        if not 0 <= off < 2048:
            raise AsmError("drain offset is 11 bits (0..2047)")
        imm = off
        for f, b in (("agu", 17), ("publish", 16), ("toggle", 15), ("residual", 14), ("argmin", 13)):
            if f in fl: imm |= 1 << b
        if "argmin" in fl and "publish" not in fl:
            raise AsmError("argmin flag only has effect together with publish")
        if "residual" in fl:
            sys.stderr.write("note: RESIDUAL must not be used while POOL_CONFIG enable=1\n")
        return enc(mn, imm=imm)
    if mn == "AGU_CONFIG":
        need(4); return _agu_cfg(a, equ)
    if mn == "AGU_ADV":
        need(1); return enc(mn, _int(a[0], equ), imm=0)
    if mn == "AGU_CFG2":
        need(3); return enc(mn, _int(a[0], equ), _reg(a[1]), imm=_imm(_int(a[2], equ), 14, False))
    if mn == "QUANT_CONFIG":
        kv, fl, pos = _kw(a, equ)
        if len(pos) != 2:
            raise AsmError("QUANT_CONFIG m0, shift [,relu]")
        m0, sh = _int(pos[0], equ), _int(pos[1], equ)
        if not 0 <= m0 <= 0xFFFF:
            raise AsmError("M0 is unsigned 16-bit")
        if not 0 <= sh <= 31:
            raise AsmError("shift is 5 bits")
        imm = m0 | (int("relu" in fl) << 16) | (sh >> 4) << 17
        return enc(mn, sh & 15, imm=imm)
    if mn == "CONV_CONFIG":
        kv, fl, pos = _kw(a, equ)
        try:
            stride, pad = _int(kv["stride"], equ), _int(kv.get("pad", "0"), equ)
            idim, odim, q = _int(kv["in"], equ), _int(kv["out"], equ), _int(kv["quarters"], equ)
        except KeyError as e:
            raise AsmError(f"CONV_CONFIG missing {e}")
        if stride not in (1, 2): raise AsmError("stride must be 1 or 2")
        if pad not in (0, 1): raise AsmError("pad must be 0 or 1")
        if not (0 < idim < 64 and 0 < odim < 64): raise AsmError("in/out dims are 6-bit (1..63)")
        if q not in QUARTERS: raise AsmError("quarters must be 1, 2 or 4")
        mode = kv.get("mode", "3x3").lower()
        if mode not in MODES: raise AsmError("mode = 3x3|1x1|dw")
        imm = stride | pad << 2 | idim << 4 | odim << 10 | QUARTERS[q] << 16
        m4 = _int(kv.get("m4", "0"), equ)          # M4: 4 output pixels per tile (one per PE row)
        if m4 not in (0, 1): raise AsmError("m4 must be 0 or 1")
        return enc(mn, MODES[mode] | m4 << 2, imm=imm)   # rd = 0 when mode omitted/3x3 and m4=0 -> V2 identical
    if mn == "POOL_CONFIG":
        kv, fl, pos = _kw(a, equ)
        w = _int(kv["w"], equ) if "w" in kv else 0
        en = _int(kv.get("enable", "1"), equ)
        base = _int(kv.get("base", "0"), equ)
        mode = kv.get("mode", "2x2").lower()
        mode_bit = 1 if (mode == "3x3" or str(kv.get("k")) == "3") else 0
        if en and not 2 <= w <= 64:
            raise AsmError("pool W must be 2..POOL_MAX_W(64)")
        if not 0 <= base < 2048: raise AsmError("pool base 11 bits")
        w_enc = 0 if w == 64 else w
        return enc(mn, mode_bit, imm=(w_enc & 63) | (en & 1) << 6 | base << 7)
    if mn == "GAP_SCALE":
        kv, fl, pos = _kw(a, equ)
        if "n" in kv:
            n = _int(kv["n"], equ)
            if not 2 <= n <= 1023: raise AsmError("GAP N must be 2..1023")
            m0 = round(65536 / n)
        elif "m0" in kv:
            m0 = _int(kv["m0"], equ)
        else:
            raise AsmError("GAP_SCALE n=N or m0=M0")
        if not 0 <= m0 <= 0xFFFF: raise AsmError("M0 is unsigned 16-bit")
        return enc(mn, imm=m0)
    if mn == "GAP_CONFIG":
        kv, fl, pos = _kw(a, equ)
        try:
            n, base = _int(kv["n"], equ), _int(kv["base"], equ)
        except KeyError as e:
            raise AsmError(f"GAP_CONFIG missing {e}")
        en = _int(kv.get("enable", "1"), equ)
        if en and not 2 <= n <= 1023: raise AsmError("GAP N must be 2..1023")
        if not 0 <= base < 2048: raise AsmError("GAP base is 11 bits")
        return enc(mn, n >> 6 & 15, imm=base | (en & 1) << 11 | (n & 63) << 12)
    raise AsmError(f"unhandled {mn}")


def _agu_cfg(a, equ):
    # AGU_CONFIG ctx, rs1(base), rs2(stride), count  -> rd=ctx rs1 rs2 imm[13:0]=count
    # rs2 [17:14] overlaps imm[17:14]; hardware reads count from imm[13:0] only.
    ctx, rs1, rs2, cnt = _int(a[0], equ), _reg(a[1]), _reg(a[2]), _int(a[3], equ)
    if not 0 <= cnt < 1 << 14:
        raise AsmError("count is 14 bits")
    return OPS["AGU_CONFIG"] << 26 | ctx << 22 | rs1 << 18 | rs2 << 14 | cnt


# ---------------------------------------------------------------- disassembler
def disasm(w):
    op = w >> 26 & 63
    mn = NAMES.get(op)
    if mn is None:
        return f".word 0x{w:08X}"
    rd, rs1, rs2 = w >> 22 & 15, w >> 18 & 15, w >> 14 & 15
    imm = w & 0x3FFFF
    if mn in R3: return f"{mn} r{rd}, r{rs1}, r{rs2}"
    if mn in R2: return f"{mn} r{rd}, r{rs1}"
    if mn in ("ZERO", "RNG_NEXT"): return f"{mn} r{rd}"
    if mn == "MOVI":
        return f"MOVI r{rd}, {imm - (1 << 18) if imm >> 17 else imm}"
    if mn == "SHIFT": return f"SHIFT r{rd}, r{rs1}, {w >> 9 & 31}, {'R' if w >> 8 & 1 else 'L'}"
    if mn in ("LOAD", "LOAD_OUT", "STORE"): return f"{mn} r{rd}, {imm}"
    if mn in ("BRANCH", "JUMP"): return f"{mn} {imm}"
    if mn == "LOOP": return f"LOOP r{rs1}, {imm}"
    if mn in ("NOP", "HALT", "SYS_START"): return mn
    if mn == "SYS_LOAD":
        f = [n for b, n in ((14, "gather"), (17, "agu")) if imm >> b & 1]
        return f"SYS_LOAD {imm & 1023}, k={imm >> 10 & 15}" + "".join(", " + x for x in f)
    if mn == "SYS_DRAIN":
        f = [n for b, n in ((17, "agu"), (16, "publish"), (15, "toggle"), (14, "residual"), (13, "argmin")) if imm >> b & 1]
        return f"SYS_DRAIN {imm & 2047}" + "".join(", " + x for x in f)
    if mn == "AGU_CONFIG": return f"AGU_CONFIG {rd}, r{rs1}, r{rs2}, {imm & 0x3FFF}"
    if mn == "AGU_ADV": return f"AGU_ADV {rd}"
    if mn == "AGU_CFG2": return f"AGU_CFG2 {rd}, r{rs1}, {imm & 0x3FFF}"
    if mn == "QUANT_CONFIG":
        return f"QUANT_CONFIG {imm & 0xFFFF}, {(imm >> 17 & 1) << 4 | rd}" + (", relu" if imm >> 16 & 1 else "")
    if mn == "CONV_CONFIG":
        q = {0: 1, 1: 2, 3: 4}.get(imm >> 16 & 3, "?")
        m = {0: "3x3", 1: "1x1", 2: "dw"}.get(rd & 3, "?")
        return (f"CONV_CONFIG stride={imm & 3} pad={imm >> 2 & 3} in={imm >> 4 & 63} out={imm >> 10 & 63} quarters={q} mode={m}"
                + (" m4=1" if rd >> 2 & 1 else ""))
    if mn == "GAP_SCALE": return f"GAP_SCALE m0={imm & 0xFFFF}"
    if mn == "GAP_CONFIG": return f"GAP_CONFIG n={(rd << 6) | (imm >> 12 & 63)} base={imm & 2047} enable={imm >> 11 & 1}"
    if mn == "POOL_CONFIG":
        w_val = 64 if (imm & 63) == 0 and (imm >> 6 & 1) else (imm & 63)
        m_str = " mode=3x3" if (rd & 1) else ""
        return f"POOL_CONFIG w={w_val} enable={imm >> 6 & 1} base={imm >> 7 & 2047}{m_str}"
    return f"{mn} r{rd}, r{rs1}, r{rs2}"       # MASK_SET/SET_PRECISION/SYS_CLEAR handled below


def _disasm_full(w):
    op = w >> 26 & 63
    if NAMES.get(op) in ("MASK_SET", "SET_PRECISION", "SYS_CLEAR"):
        return f"{NAMES[op]} {w & 0x3FFFF}"
    return disasm(w)


def write_hex(words, path):
    with open(path, "w") as f:
        f.writelines(f"{w:08X}\n" for w in words)


def read_hex(path):
    return [int(l.strip(), 16) for l in open(path) if l.strip() and not l.startswith("//")]


def _selftest():
    src = """
    .v3_mode wide
    .num_classes 6
    .equ N, 16
    start:
      CONV_CONFIG stride=1 pad=0 in=28 out=26 quarters=2
      CONV_CONFIG stride=1 pad=0 in=4 out=4 quarters=2 mode=1x1
      POOL_CONFIG w=24 enable=1 base=100
      QUANT_CONFIG 32768, 19, relu
      SYS_LOAD 0, k=9, agu
      SYS_START
      SYS_DRAIN 5, publish, argmin
      MOVI r1, N
    loop:
      ADD r2, r2, r1
      LOOP r1, loop
      ARGMIN r3, r2
      GAP_SCALE n=49
      GAP_CONFIG n=49 base=60
      HALT
    """
    words, meta, _ = assemble(src)
    # CONV_CONFIG without mode must have rd == 0 (V2 byte-identical)
    assert (words[0] >> 22 & 15) == 0 and OPS["CONV_CONFIG"] == words[0] >> 26
    assert (words[1] >> 22 & 15) == 1                      # 1x1 mode in rd[1:0]
    assert words[2] >> 26 == 0x29 and (words[2] & 63) == 24 and (words[2] >> 6 & 1) and (words[2] >> 7 & 2047) == 100
    assert words[6] >> 26 == 0x1B and (words[6] >> 13 & 1) and (words[6] >> 16 & 1) and (words[6] & 2047) == 5
    assert words[10] >> 26 == 0x28
    assert (words[9] & 0x3FFFF) == 8                       # label 'loop' = instr 8
    assert words[11] >> 26 == 0x2A and (words[11] & 0xFFFF) == 1337
    g = words[12]; assert g >> 26 == 0x2B and (g >> 22 & 15, g >> 12 & 63) == (0, 49) and (g & 2047) == 60 and g >> 11 & 1
    assert _disasm_full(g) == "GAP_CONFIG n=49 base=60 enable=1"
    assert assemble("GAP_CONFIG n=1023 base=2047")[0][0] >> 22 & 15 == 15
    assert meta["v3_wide"] and meta["num_classes"] == 6
    # QUANT_CONFIG round trip incl. 5-bit shift
    w, _, _ = assemble("QUANT_CONFIG 1234, 19, relu")
    assert _disasm_full(w[0]) == "QUANT_CONFIG 1234, 19, relu", _disasm_full(w[0])
    w, _, _ = assemble("QUANT_CONFIG 1234, 7")
    assert w[0] >> 22 & 15 == 7 and not (w[0] >> 17 & 1)
    for x in words:                                        # every word disassembles and re-assembles identically
        t = _disasm_full(x)
        if t.startswith("LOOP") or t.startswith("BRANCH") or t.startswith("JUMP"):
            continue
        assert assemble(t)[0][0] == x, (t, hex(x))
    print("asm selftest OK:", len(words), "instructions")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?")
    ap.add_argument("-o", "--out")
    ap.add_argument("--json")
    ap.add_argument("--list")
    ap.add_argument("--disasm", action="store_true")
    ap.add_argument("--auto-halt", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.src:
        ap.error("source file required")
    if a.disasm:
        for i, w in enumerate(read_hex(a.src)):
            print(f"{i:04d}: {w:08X}  {_disasm_full(w)}")
        return
    try:
        words, meta, lst = assemble(open(a.src).read())
    except AsmError as e:
        sys.exit(f"asm error: {e}")
    if a.auto_halt and (not words or words[-1] >> 26 != OPS["HALT"]):
        words.append(enc("HALT", imm=0)); meta["n_instr"] += 1
    out = a.out or re.sub(r"\.\w+$", "", a.src) + ".hex"
    write_hex(words, out)
    json.dump(meta, open(a.json or re.sub(r"\.hex$", "", out) + ".json", "w"), indent=2)
    if a.list:
        open(a.list, "w").write("\n".join(lst) + "\n")
    print(f"{len(words)} instructions -> {out}")


if __name__ == "__main__":
    main()
