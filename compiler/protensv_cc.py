#!/usr/bin/env python3
"""
==============================================================================
ProTENS-V C-to-Microcode Compiler (protensv_cc.py)  -  toolchain v3.1
Translates ProTENS-V C API source files (.c) into hardware assembly (.s),
machine hex (.hex) and a performance / resource report (_report.json)
for the ProTENS-V V3.0 / V3.4M 4-core systolic tensor accelerator.

New in 3.2
  * Dual C syntax: struct style (protensv_conv2d(&l0)) AND natural calls
    (conv2d(...), maxpool2d(...), conv1x1(...), conv1x1_publish(...), ...)
  * M4 mode (.m4 = 1 / M4_ON): 4-pixel parallel spatial execution; emits m4=1,
    tiles/4 and cycles/4
  * Multi-head outputs: publish layers (SYS_DRAIN n, publish) branch off the
    current feature map without toggling the ping-pong bank
  * protensv_rgb_to_gray(): 1x1 conv, weights [77,150,29], shift 8
  * Channel tiling for in_c/out_c > 16 lanes (see warnings: verify on RTL)

New in 3.1
  * Conv2D modes: standard 3x3, pointwise 1x1, depthwise (mode = CONV_MODE_DW)
  * Spatial zero-padding (0 or 1) validated against the CONV_CONFIG encoding
  * Automatic ping-pong bank tracking (Bank A <-> Bank B): omitted .in_bank /
    .out_bank fields are assigned, conflicting ones are reported
  * Comments are stripped before parsing (commented-out layers are ignored)
  * Hardware-limit checks with source line numbers (dims, pool width, lanes)
  * Report: per-layer table, MAC utilization, DSP48E1 utilization (80 / 220),
    estimated PL power and energy per inference
==============================================================================
"""

import os
import sys
import re
import math
import json
import argparse

try:
    from . import protensv_asm
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import protensv_asm

TOOLCHAIN_VERSION = "3.2"

# ---------------------------------------------------------------- hardware model
HW = {
    "device": "XC7Z020-1CLG400C",
    "cores": 4,
    "macs": 64,
    "lanes": 16,
    "bank_rows": 2048,
    "dsp_total": 220,
    "dsp_mac": 64,          # 4 cores x 16 PEs, one DSP48E1 per MAC
    "dsp_requant": 16,      # 4 cores x 4 drain lanes, M0 multiplier
    "lut_total": 53200,
    "lut_used": 21186,
    "bram36_total": 140,
    "bram36_used": 104,
    # Vivado power estimate at 12.5 MHz (project power report)
    "pl_dynamic_w_at_ref": 0.448,
    "pl_static_w": 0.142,
    "ps_w": 0.660,
    "ref_clock_mhz": 12.5,
    "max_dim": 63,
    "max_channels": 64,     # 4 row groups of 16 lanes (tiling model)
    "max_dest": 2047,       # SYS_DRAIN offset is 11 bits          # CONV_CONFIG in/out fields are 6-bit
    "pool_max_w": 64,       # POOL_MAX_W in accelerator_pkg.vh (V3: 64)
}

CONV_MODES = {0: "3x3", 1: "1x1", 2: "dw"}
CONSTANTS = {
    "BANK_A": 0, "BANK_B": 1,
    "ACTIVATION_NONE": 0, "ACTIVATION_RELU": 1,
    "PREC_INT8": 0, "PREC_INT16": 1, "PREC_INT32": 2,
    "CONV_MODE_STD": 0, "CONV_MODE_3X3": 0, "CONV_MODE_1X1": 1,
    "CONV_MODE_PW": 1, "CONV_MODE_DW": 2, "CONV_MODE_DEPTHWISE": 2,
    "true": 1, "false": 0,
    # natural-syntax aliases
    "NONE": 0, "LINEAR": 0, "RELU": 1, "M4_OFF": 0, "M4_ON": 1,
}
RGB2GRAY_W = (38, 75, 14)           # (77,150,29)>>1; sum=127 -> shift 7, M0=1 (signed INT8 safe)
BANK_NAME = {0: "A", 1: "B"}


class CompileError(Exception):
    """Fatal source error, carries the source line when known."""

    def __init__(self, msg, line=None):
        self.line = line
        super().__init__(f"line {line}: {msg}" if line else msg)


class LayerConfig:
    def __init__(self, layer_type, name="", line=None):
        self.type = layer_type
        self.name = name
        self.line = line
        self.params = {}

    def __repr__(self):
        return f"<LayerConfig {self.type} {self.name} @{self.line}: {self.params}>"


def strip_comments(code):
    """Remove /* */ and // comments but keep newlines so line numbers survive."""
    def keep_newlines(m):
        return re.sub(r"[^\n]", " ", m.group(0))
    code = re.sub(r"/\*[\s\S]*?\*/", keep_newlines, code)
    code = re.sub(r"//[^\n]*", keep_newlines, code)
    return code


def conv_out_dim(size, k, stride, pad):
    return (size + 2 * pad - k) // stride + 1


def pool_out_dim(size, k=2, stride=2):
    return (size - k) // stride + 1


class ProTENSVCompiler:
    def __init__(self):
        self.num_classes = 10
        self.layers = []
        self.warnings = []
        self.layer_reports = []
        self.total_macs = 0
        self.estimated_cycles = 0
        self.max_rows = 0
        self.m4_extra_capacity = 0      # extra MAC-slots per cycle*64 from M4 layers
        self.m4_used = False

    # ------------------------------------------------------------ diagnostics
    def warn(self, msg, line=None):
        self.warnings.append(f"line {line}: {msg}" if line else msg)

    # ------------------------------------------------------------ parsing
    # natural-syntax signatures: name -> (parameter names, minimum arg count, fixed params)
    NATURAL = {
        "conv2d": (["in_bank", "out_bank", "in_h", "in_w", "in_c", "out_c", "kernel_size", "stride",
                    "padding", "m0", "shift", "activation", "m4"], 12, {}),
        "conv1x1": (["in_bank", "out_bank", "in_h", "in_w", "in_c", "out_c", "m0", "shift",
                     "activation", "m4"], 9, {"kernel_size": 1, "stride": 1, "padding": 0}),
        "conv1x1_publish": (["in_bank", "in_h", "in_w", "in_c", "out_c", "m0", "shift",
                             "activation", "m4", "dest"], 8,
                            {"kernel_size": 1, "stride": 1, "padding": 0, "publish": 1}),
        "maxpool2d": (["in_h", "in_w", "kernel_size", "stride"], 4, {}),
        "gap": (["spatial_n"], 1, {}),
        "dense": (["in_bank", "out_bank", "in_features", "out_features", "m0", "shift", "activation"], 7, {}),
        "rgb_to_gray": (["in_bank", "out_bank", "in_w", "in_h"], 4,
                        {"in_c": 3, "out_c": 1, "kernel_size": 1, "stride": 1, "padding": 0,
                         "m0": 1, "shift": 7, "activation": 0, "rgb": 1}),
    }
    STRUCT_FUNCS = {"conv2d": "conv2d", "maxpool2d": "pool2d", "gap": "gap", "dense": "dense"}
    CALL_RE = re.compile(r"(?<![\w.])(?:protensv_)?(init|conv2d|conv1x1_publish|conv1x1|maxpool2d|gap|dense|"
                         r"rgb_to_gray|argmax|finish)\s*\(([^()]*)\)")
    DECL_WORDS = {"void", "int", "static", "extern", "inline", "return", "uint8_t", "bool"}

    def _eval(self, tok, line, what):
        tok = tok.strip()
        if tok in CONSTANTS:
            return CONSTANTS[tok]
        try:
            return int(re.sub(r"(?<=[0-9a-fA-F])[uUlL]+$", "", tok), 0)
        except ValueError:
            raise CompileError(f"{what}: cannot evaluate '{tok}' (use an integer literal or a protensv.h constant)", line)

    def parse_c_source(self, c_code):
        self.layers, self.warnings = [], []
        self.num_classes = 10
        code = strip_comments(c_code)

        def line_of(pos):
            return code.count("\n", 0, pos) + 1

        # ---- Style A: struct initialisers
        structs = {}
        for kind in ("conv2d", "pool2d", "gap", "dense"):
            for sm in re.finditer(rf"protensv_{kind}_t\s+([A-Za-z_]\w*)\s*=\s*\{{([^}}]*)\}}\s*;", code):
                name = sm.group(1)
                if name in structs:
                    raise CompileError(f"duplicate layer variable '{name}'", line_of(sm.start()))
                structs[name] = (kind, self._parse_struct_body(sm.group(2), line_of(sm.start())), line_of(sm.start()))

        # ---- both call styles, processed in source order
        init_seen = False
        for cm in self.CALL_RE.finditer(code):
            fn, argtxt, ln = cm.group(1), cm.group(2).strip(), line_of(cm.start())
            before = re.search(r"([A-Za-z_]\w*)\s+$", code[max(0, cm.start() - 40):cm.start()])
            if before and before.group(1) in self.DECL_WORDS and before.group(1) != "return":
                continue                                  # prototype / definition, not a call
            full = cm.group(0).strip()

            if fn == "init":
                n = self._eval(argtxt, ln, "init")
                if not 1 <= n <= 15:
                    raise CompileError("protensv_init: num_classes must be 1..15 (V3_MODE[7:4])", ln)
                self.num_classes, init_seen = n, True
                continue
            if fn in ("argmax", "finish"):
                self.layers.append(LayerConfig("argmax" if fn == "argmax" else "halt", fn, ln))
                continue

            if argtxt.startswith("&"):                    # Style A call: conv2d(&var)
                var = argtxt[1:].strip()
                if fn not in self.STRUCT_FUNCS:
                    raise CompileError(f"{full}: '{fn}' does not take a struct pointer", ln)
                want = self.STRUCT_FUNCS[fn]
                if var not in structs:
                    raise CompileError(f"{full}: '{var}' is not a declared protensv_{want}_t", ln)
                kind, params, _ = structs[var]
                if kind != want:
                    raise CompileError(f"protensv_{fn} expects protensv_{want}_t but '{var}' is protensv_{kind}_t", ln)
                cfg = LayerConfig(fn, var, ln)
                cfg.params = dict(params)
                self.layers.append(cfg)
                continue

            # Style B: natural call with positional arguments
            names, minimum, fixed = self.NATURAL[fn]
            args = [a for a in (x.strip() for x in argtxt.split(",")) if a != ""] if argtxt else []
            if not minimum <= len(args) <= len(names):
                want = f"{minimum}" if minimum == len(names) else f"{minimum}..{len(names)}"
                raise CompileError(f"{fn}(): expected {want} arguments ({', '.join(names)}), got {len(args)}", ln)
            params = dict(fixed)
            for nm, a in zip(names, args):
                params[nm] = self._eval(a, ln, f"{fn}() argument '{nm}'")
            if fn == "maxpool2d":
                params["pool_w"] = params["in_w"]
            ltype = {"conv1x1": "conv2d", "conv1x1_publish": "conv2d", "rgb_to_gray": "conv2d"}.get(fn, fn)
            cfg = LayerConfig(ltype, fn, ln)
            cfg.params = params
            self.layers.append(cfg)

        if not init_seen:
            self.warn("protensv_init() not found; assuming 10 classes")
        if not self.layers:
            raise CompileError("no ProTENS-V layer calls found (protensv_conv2d / conv2d / protensv_dense / ...)")
        if self.layers[-1].type != "halt":
            self.warn("protensv_finish() missing; HALT appended automatically")
            self.layers.append(LayerConfig("halt", "auto", None))
        return len(self.layers)

    def _parse_struct_body(self, body, line):
        params = {}
        for item in re.finditer(r"\.([A-Za-z_]\w*)\s*=\s*([^,]+)", body):
            k, v = item.group(1), item.group(2).strip()
            params[k] = self._eval(v, line, f"field .{k}")
        return params

    # ------------------------------------------------------------ code generation
    def generate_assembly(self):
        A = []
        emit = A.append
        emit("# ==============================================================================")
        emit(f"# ProTENS-V V3.0/V3.4M Autonomous Microcode  (protensv_cc {TOOLCHAIN_VERSION})")
        emit("# Target: Xilinx Zynq-7000 (XC7Z020) on TUL PYNQ-Z2")
        emit("# Bank convention: input image preloaded in Bank A; layers ping-pong A <-> B")
        emit("# ==============================================================================\n")
        emit(".v3_mode wide")
        emit(f".num_classes {self.num_classes}\n")
        emit("MASK_SET 0xFFFF")
        emit("SET_PRECISION 0\n")

        self.layer_reports = []
        total_cycles, total_macs = 16, 0
        cur_bank = 0                      # Bank A holds the input image
        shape = None                      # (h, w, c) of the tensor in cur_bank
        max_rows = 0
        wgt_cursor = 0                    # running weight-BRAM row cursor across layers
        bias_cursor = 0                   # running bias-BRAM row cursor across layers
        pool_on_w = None                  # non-None when streaming MaxPool is enabled
        gap_on_n = None                   # non-None when streaming GAP is enabled
        idx = 0
        i = 0
        L = self.layers

        while i < len(L):
            layer = L[i]
            p = layer.params

            if layer.type == "conv2d":
                in_h, in_w, in_c = p.get("in_h"), p.get("in_w"), p.get("in_c", 1)
                if in_h is None or in_w is None:
                    if shape is None:
                        raise CompileError(f"{layer.name}: .in_h / .in_w required for the first layer", layer.line)
                    in_h, in_w = shape[0], shape[1]
                    in_c = p.get("in_c", shape[2])
                if shape and (in_h, in_w, in_c) != shape:
                    self.warn(f"{layer.name}: declared input {in_h}x{in_w}x{in_c} but previous layer produced "
                              f"{shape[0]}x{shape[1]}x{shape[2]}", layer.line)
                k = p.get("kernel_size", 1 if p.get("mode") == 1 else 3)
                stride, pad = p.get("stride", 1), p.get("padding", 0)
                mode = p.get("mode", 1 if k == 1 else 0)
                if mode not in CONV_MODES:
                    raise CompileError(f"{layer.name}: .mode must be CONV_MODE_STD, CONV_MODE_1X1 or CONV_MODE_DW", layer.line)
                if mode == 1 and k != 1:
                    raise CompileError(f"{layer.name}: CONV_MODE_1X1 requires kernel_size = 1", layer.line)
                if mode != 1 and k == 1:
                    mode = 1
                if mode in (0, 2) and k != 3:
                    raise CompileError(f"{layer.name}: hardware AGU supports 3x3 (std/depthwise) and 1x1 kernels only", layer.line)
                if mode == 1 and (stride, pad) != (1, 0):
                    self.warn(f"{layer.name}: 1x1 conv is always emitted with stride=1 pad=0 "
                              f"(got stride={stride} pad={pad}); using stride=1 pad=0", layer.line)
                    stride, pad = 1, 0
                out_c = p.get("out_c", in_c if mode == 2 else 8)
                if mode == 2 and out_c != in_c:
                    raise CompileError(f"{layer.name}: depthwise conv needs out_c == in_c ({in_c})", layer.line)
                if stride not in (1, 2):
                    raise CompileError(f"{layer.name}: stride must be 1 or 2", layer.line)
                if pad not in (0, 1):
                    raise CompileError(f"{layer.name}: padding must be 0 or 1 (2-bit field, virtual zero-pad row)", layer.line)
                for nm, v in (("in_c", in_c), ("out_c", out_c)):
                    if not 1 <= v <= HW["max_channels"]:
                        raise CompileError(f"{layer.name}: {nm}={v} must be 1..{HW['max_channels']}", layer.line)
                if mode == 2 and in_c > HW["lanes"]:
                    raise CompileError(f"{layer.name}: depthwise conv supports at most {HW['lanes']} channels", layer.line)
                groups = math.ceil(in_c / HW["lanes"])               # 16-lane row groups per pixel
                passes = math.ceil(out_c / HW["lanes"])              # output-channel passes
                if groups > 1 or passes > 1:
                    self.warn(f"{layer.name}: channel tiling ({in_c}->{out_c} channels over 16 lanes: {groups} row "
                              f"group(s), {passes} pass(es)) follows the dense-layer convention (bias row j / drain row j); "
                              "verify against the RTL before silicon use", layer.line)
                out_h = conv_out_dim(in_h, k, stride, pad)
                out_w = conv_out_dim(in_w, k, stride, pad)
                if out_h < 1 or out_w < 1:
                    raise CompileError(f"{layer.name}: output size {out_h}x{out_w} is empty", layer.line)
                if not (1 <= in_w <= HW["max_dim"] and 1 <= out_w <= HW["max_dim"]):
                    raise CompileError(f"{layer.name}: CONV_CONFIG in/out width must be 1..63 (got {in_w}->{out_w})", layer.line)
                tiles_full = out_h * out_w
                m4 = bool(p.get("m4", 0))
                if p.get("m4", 0) not in (0, 1):
                    raise CompileError(f"{layer.name}: m4 must be 0/1 (M4_OFF/M4_ON)", layer.line)
                tiles = math.ceil(tiles_full / 4) if m4 else tiles_full
                if m4 and tiles_full < 4:
                    self.warn(f"{layer.name}: M4 on a {tiles_full}-tile layer gives no real speed-up "
                              "(fewer than 4 output pixels)", layer.line)
                elif m4 and tiles_full % 4:
                    self.warn(f"{layer.name}: M4: {tiles_full} tiles -> {tiles} groups of 4 "
                              f"({tiles * 4 - tiles_full} idle pixel slot(s) in the last group)", layer.line)
                m0, shift, relu = p.get("m0", 1 << 15), p.get("shift", 19), p.get("activation", 1)
                if not 0 <= m0 <= 0xFFFF:
                    raise CompileError(f"{layer.name}: m0 must be 0..65535 (unsigned 16-bit)", layer.line)
                if not 0 <= shift <= 31:
                    raise CompileError(f"{layer.name}: shift must be 0..31", layer.line)
                publish = bool(p.get("publish", 0))
                dest = p.get("dest", 0)
                if dest < 0:
                    raise CompileError(f"{layer.name}: dest must be 0..{HW['max_dest']}", layer.line)
                if dest + passes - 1 > HW["max_dest"]:
                    raise CompileError(f"{layer.name}: dest {dest}+{passes - 1} exceeds the 11-bit drain offset", layer.line)

                in_bank, out_bank = self._banks(layer, cur_bank, publish)

                # Input channel quarters per spatial tap (simt_agu.v quarters_r walks INPUT channels)
                q_in_per_grp = 1 if min(in_c, HW["lanes"]) <= 4 else (2 if min(in_c, HW["lanes"]) <= 8 else 4)
                if mode == 2:
                    k_chunks = 9
                    wgt_stride = 1
                    wgt_rows_per_pass = 9
                    macs = tiles_full * k * k * in_c
                elif mode == 1:
                    k_chunks = q_in_per_grp * groups
                    wgt_stride = 4
                    wgt_rows_per_pass = k_chunks * 4
                    macs = tiles_full * in_c * out_c
                else:
                    k_chunks = 9 * q_in_per_grp * groups
                    wgt_stride = 1 if (in_c == 1) else 4
                    wgt_rows_per_pass = 9 if (in_c == 1) else k_chunks * 4
                    macs = tiles_full * k * k * in_c * out_c

                # fused streaming units on the drain path
                fused, pool, gap = [], None, None
                res_h, res_w = out_h, out_w
                if i + 1 < len(L) and L[i + 1].type == "maxpool2d":
                    i += 1
                    pp = L[i].params
                    pk, ps = pp.get("kernel_size", 2), pp.get("stride", 2)
                    if (pk, ps) != (2, 2):
                        raise CompileError(f"{L[i].name}: streaming MaxPool supports 2x2 stride 2 only", L[i].line)
                    pool_w = pp.get("pool_w", out_w)
                    if pool_w != out_w:
                        self.warn(f"{L[i].name}: pool_w={pool_w} but the conv output width is {out_w}; using {out_w}", L[i].line)
                        pool_w = out_w
                    if "in_h" in pp and pp["in_h"] != out_h:
                        self.warn(f"{L[i].name}: declared pool input height {pp['in_h']} but the conv output is "
                                  f"{out_h}x{out_w}", L[i].line)
                    if not 2 <= pool_w <= HW["pool_max_w"]:
                        raise CompileError(f"{L[i].name}: line buffer supports widths 2..{HW['pool_max_w']} (got {pool_w})", L[i].line)
                    res_h, res_w = pool_out_dim(out_h), pool_out_dim(out_w)
                    pool = pool_w
                    fused.append(f"MaxPool2D 2x2/s2 {out_h}x{out_w}->{res_h}x{res_w}")
                if i + 1 < len(L) and L[i + 1].type == "gap":
                    i += 1
                    gp = L[i].params
                    n_calc = res_h * res_w
                    n = gp.get("spatial_n", n_calc)
                    if n != n_calc:
                        self.warn(f"{L[i].name}: spatial_n={n} but the tensor reaching GAP is {res_h}x{res_w} "
                                  f"(N={n_calc}). Check the pooling geometry; 2x2/s2 on {out_h}x{out_w} gives {res_h}x{res_w}.",
                                  L[i].line)
                    if not 2 <= n <= 1023:
                        raise CompileError(f"{L[i].name}: GAP N must be 2..1023", L[i].line)
                    m0r = gp.get("m0_reciprocal", round(65536 / n))
                    if m0r != round(65536 / n):
                        self.warn(f"{L[i].name}: m0_reciprocal={m0r} but round(65536/{n}) = {round(65536 / n)}", L[i].line)
                    gap = (n, m0r)
                    fused.append(f"GAP N={n} M0={m0r}")
                    res_h, res_w = 1, 1
                elif i + 1 < len(L) and L[i + 1].type == "maxpool2d":
                    raise CompileError("two consecutive MaxPool layers cannot both be fused", L[i + 1].line)

                rows_written = res_h * res_w * passes
                max_rows = max(max_rows, rows_written, in_h * in_w * groups)
                if rows_written > HW["bank_rows"] or in_h * in_w * groups > HW["bank_rows"]:
                    raise CompileError(f"{layer.name}: feature map exceeds {HW['bank_rows']} rows per bank", layer.line)

                layer_wgt_base = p.get("wgt_base", wgt_cursor)
                layer_bias_base = p.get("bias_row", bias_cursor)

                emit("# ------------------------------------------------------------------------------")
                if p.get("rgb"):
                    emit(f"# LAYER {idx}: RGB->Gray {in_w}x{in_h}  (1x1 conv, weights {list(RGB2GRAY_W)}, shift {shift}, M0={m0};")
                    emit(f"#          wgt_base={layer_wgt_base}, bias_row={layer_bias_base}, 0 extra FPGA LUTs)")
                else:
                    emit(f"# LAYER {idx}: Conv2D[{CONV_MODES[mode]}] {in_h}x{in_w}x{in_c} -> {out_h}x{out_w}x{out_c}"
                         f"  k={k} s={stride} p={pad}  ({tiles} tiles{' = ' + str(tiles_full) + '/4, M4' if m4 else ''})")
                    emit(f"#          wgt_base={layer_wgt_base} ({passes * wgt_rows_per_pass} rows), bias_base={layer_bias_base}")
                if publish:
                    emit(f"# Bank {BANK_NAME[in_bank]} -> PUBLISH (output head, drain offset {dest}); bank not toggled")
                else:
                    emit(f"# Bank {BANK_NAME[in_bank]} -> Bank {BANK_NAME[out_bank]}")
                for f in fused:
                    emit(f"# FUSED on drain path: {f}")
                emit("# ------------------------------------------------------------------------------")

                if pool_on_w is not None and not pool:
                    emit(f"POOL_CONFIG w={pool_on_w} enable=0 base=0")
                    pool_on_w = None
                if gap_on_n is not None and not gap:
                    emit(f"GAP_CONFIG n={gap_on_n} base=0 enable=0")
                    gap_on_n = None

                emit(f"QUANT_CONFIG {m0}, {shift}{', relu' if relu else ''}")
                emit("MOVI r0, 0")
                emit("MOVI r1, 1")
                # AGU_CONFIG 0 before CONV_CONFIG keeps current_layer = 6 (generic programmable AGU)
                emit(f"AGU_CONFIG 0, r0, r1, {tiles_full}")
                emit(f"CONV_CONFIG stride={stride} pad={pad} in={in_w} out={out_w} quarters={q_in_per_grp} "
                     f"mode={CONV_MODES[mode]}" + (" m4=1" if m4 else ""))
                if pool:
                    emit(f"POOL_CONFIG w={pool} enable=1 base=0 mode=2x2")
                    pool_on_w = pool
                if gap:
                    emit(f"GAP_SCALE m0={gap[1]}")
                    emit(f"GAP_CONFIG n={gap[0]} base=0 enable=1")
                    gap_on_n = gap[0]

                out_stride = passes * (4 if m4 else 1)
                emit(f"MOVI r3, {wgt_stride}")
                emit(f"MOVI r4, {out_stride}")

                for j in range(passes):
                    last = j == passes - 1
                    lbl = f"l{idx}_tile_loop" if passes == 1 else f"l{idx}_p{j}_tile_loop"
                    pass_wgt_base = layer_wgt_base + j * wgt_rows_per_pass
                    pass_bias_row = layer_bias_base + j
                    if passes > 1:
                        emit(f"# output pass {j + 1}/{passes}: channels {j * 16}..{min(out_c, j * 16 + 16) - 1}")
                    if j > 0:
                        emit(f"AGU_CONFIG 0, r0, r1, {tiles_full}")
                        emit(f"CONV_CONFIG stride={stride} pad={pad} in={in_w} out={out_w} quarters={q_in_per_grp} "
                             f"mode={CONV_MODES[mode]}" + (" m4=1" if m4 else ""))
                    emit(f"MOVI r2, {pass_wgt_base}")
                    emit(f"AGU_CONFIG 1, r2, r3, {k_chunks}")
                    if j == 0:
                        emit(f"AGU_CONFIG 2, r0, r4, {tiles}")
                    else:
                        emit(f"MOVI r5, {j}")
                        emit(f"AGU_CONFIG 2, r5, r4, {tiles}")
                    if tiles > 1:
                        emit(f"MOVI r7, {tiles}")
                        emit(f"\n{lbl}:")
                    emit(f"    AGU_CONFIG 1, r2, r3, {k_chunks}")
                    emit(f"    SYS_CLEAR {pass_bias_row}")
                    if k_chunks <= 9:
                        for _ in range(k_chunks):
                            emit("    SYS_LOAD 0, agu")
                            emit("    SYS_START")
                            emit("    AGU_ADV 0")
                            emit("    AGU_ADV 1")
                    else:
                        emit(f"    MOVI r6, {k_chunks}")
                        emit(f"{lbl}_k:")
                        emit("    SYS_LOAD 0, agu")
                        emit("    SYS_START")
                        emit("    AGU_ADV 0")
                        emit("    AGU_ADV 1")
                        emit(f"    LOOP r6, {lbl}_k")
                    if publish:
                        if tiles > 1:
                            emit(f"    SYS_DRAIN {dest + j}, agu" + (", publish" if last else ""))
                            emit("    AGU_ADV 2")
                        else:
                            emit(f"    SYS_DRAIN {dest + j}" + (", publish" if last else ""))
                    else:
                        emit("    SYS_DRAIN 0, agu")
                        emit("    AGU_ADV 2")
                    if tiles > 1:
                        emit(f"    LOOP r7, {lbl}")
                    if not publish and last:
                        emit("SYS_DRAIN 2046, toggle")
                    emit("")

                wgt_cursor = layer_wgt_base + passes * wgt_rows_per_pass
                bias_cursor = layer_bias_base + passes

                base_cyc = tiles_full * (1 + k_chunks * 5 + 2) * passes
                cyc = math.ceil(base_cyc / 4) if m4 else base_cyc
                if m4:
                    self.m4_used = True
                    self.m4_extra_capacity += cyc * HW["macs"] * 3
                if p.get("rgb"):
                    label = "RGB->Gray 1x1"
                else:
                    label = f"Conv2D {CONV_MODES[mode]}" + (" M4" if m4 else "") + (" head" if publish else "")
                out_txt = f"{res_h}x{res_w}x{out_c}"
                self.layer_reports.append(self._row(idx, label, f"{in_h}x{in_w}x{in_c}", out_txt, macs, cyc,
                                                    in_bank, out_bank, fused, layer.line))
                total_cycles += cyc
                total_macs += macs
                if not publish:                    # heads branch off the current feature map
                    shape = (res_h, res_w, out_c)
                    cur_bank = out_bank
                idx += 1

            elif layer.type in ("maxpool2d", "gap"):
                raise CompileError(f"{layer.name}: streaming {layer.type} must directly follow a protensv_conv2d "
                                   "(it runs on that layer's drain path)", layer.line)

            elif layer.type == "dense":
                in_f = p.get("in_features")
                if in_f is None:
                    if shape is None:
                        raise CompileError(f"{layer.name}: .in_features required", layer.line)
                    in_f = shape[0] * shape[1] * shape[2]
                elif shape and in_f != shape[0] * shape[1] * shape[2]:
                    self.warn(f"{layer.name}: in_features={in_f} but the previous tensor has "
                              f"{shape[0] * shape[1] * shape[2]} values", layer.line)
                out_f = p.get("out_features", self.num_classes)
                if not 1 <= out_f <= 1023:
                    raise CompileError(f"{layer.name}: out_features must be 1..1023", layer.line)
                m0, shift, relu = p.get("m0", 1 << 15), p.get("shift", 19), p.get("activation", 0)
                if not 0 <= m0 <= 0xFFFF:
                    raise CompileError(f"{layer.name}: m0 must be 0..65535", layer.line)
                in_bank, out_bank = self._banks(layer, cur_bank)
                k_chunks = math.ceil(in_f / 4)
                passes = math.ceil(out_f / HW["lanes"])     # output tiling: 16 lanes per 128-bit row
                q_in_per_grp = 1 if min(in_f, HW["lanes"]) <= 4 else (2 if min(in_f, HW["lanes"]) <= 8 else 4)
                wgt_rows_per_pass = k_chunks * 4
                layer_wgt_base = p.get("wgt_base", wgt_cursor)
                layer_bias_base = p.get("bias_row", bias_cursor)
                macs = in_f * out_f
                emit("# ------------------------------------------------------------------------------")
                emit(f"# LAYER {idx}: Dense {in_f} -> {out_f}   Bank {BANK_NAME[in_bank]} -> Bank {BANK_NAME[out_bank]}")
                emit(f"#          wgt_base={layer_wgt_base} ({passes * wgt_rows_per_pass} rows), bias_base={layer_bias_base}")
                if passes > 1:
                    emit(f"# Output tiling: {passes} passes of 16 lanes; pass j clears with bias row {layer_bias_base}+j")
                emit("# ------------------------------------------------------------------------------")
                if pool_on_w is not None:
                    emit(f"POOL_CONFIG w={pool_on_w} enable=0 base=0")
                    pool_on_w = None
                if gap_on_n is not None:
                    emit(f"GAP_CONFIG n={gap_on_n} base=0 enable=0")
                    gap_on_n = None
                emit(f"QUANT_CONFIG {m0}, {shift}{', relu' if relu else ''}")
                emit("MOVI r0, 0")
                emit("MOVI r1, 1")
                emit("MOVI r3, 4")
                emit(f"AGU_CONFIG 0, r0, r1, {in_f}")
                emit(f"CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters={q_in_per_grp} mode=1x1")
                is_output = not any(l.type == "dense" for l in L[i + 1:])
                for j in range(passes):
                    last = j == passes - 1
                    pass_wgt_base = layer_wgt_base + j * wgt_rows_per_pass
                    if j > 0:
                        emit(f"AGU_CONFIG 0, r0, r1, {in_f}")
                        emit(f"CONV_CONFIG stride=1 pad=0 in=1 out=1 quarters={q_in_per_grp} mode=1x1")
                    emit(f"MOVI r2, {pass_wgt_base}")
                    emit(f"AGU_CONFIG 1, r2, r3, {k_chunks}")
                    emit(f"MOVI r5, {j}")
                    emit("AGU_CONFIG 2, r5, r1, 1")
                    emit(f"SYS_CLEAR {layer_bias_base + j}")
                    if k_chunks <= 9:
                        for _ in range(k_chunks):
                            emit("SYS_LOAD 0, agu")
                            emit("SYS_START")
                            emit("AGU_ADV 0")
                            emit("AGU_ADV 1")
                    else:
                        lbl = f"l{idx}_p{j}_k"
                        emit(f"MOVI r6, {k_chunks}")
                        emit(f"{lbl}:")
                        emit("    SYS_LOAD 0, agu")
                        emit("    SYS_START")
                        emit("    AGU_ADV 0")
                        emit("    AGU_ADV 1")
                        emit(f"    LOOP r6, {lbl}")
                    if is_output and last:
                        emit(f"SYS_DRAIN {j}, publish")
                    else:
                        emit("SYS_DRAIN 0, agu")
                        if last:
                            emit("SYS_DRAIN 2046, toggle")
                emit("")
                wgt_cursor = layer_wgt_base + passes * wgt_rows_per_pass
                bias_cursor = layer_bias_base + passes
                cyc = passes * (1 + k_chunks * 5 + 4)
                self.layer_reports.append(self._row(idx, "Dense", str(in_f), str(out_f), macs, cyc,
                                                    in_bank, out_bank,
                                                    [f"{passes} output passes"] if passes > 1 else [], layer.line))
                total_cycles += cyc
                total_macs += macs
                shape = (1, 1, out_f)
                cur_bank = out_bank
                idx += 1
                if out_f != self.num_classes and not (i + 1 < len(L) and L[i + 1].type == "dense"):
                    self.warn(f"{layer.name}: final dense has {out_f} outputs but protensv_init declares "
                              f"{self.num_classes} classes", layer.line)

            elif layer.type == "argmax":
                emit("# Output winner classification")
                emit("LOAD_OUT r0, 0")
                emit("ARGMAX r1, r0\n")
                total_cycles += 4

            elif layer.type == "halt":
                emit("HALT")
                total_cycles += 1
            i += 1

        self.estimated_cycles = total_cycles
        self.total_macs = total_macs
        self.max_rows = max_rows
        return "\n".join(A) + "\n"

    def _banks(self, layer, cur_bank, publish=False):
        p = layer.params
        auto = []
        if "in_bank" in p:
            in_bank = p["in_bank"]
            if in_bank not in (0, 1):
                raise CompileError(f"{layer.name}: in_bank must be BANK_A or BANK_B", layer.line)
            if in_bank != cur_bank:
                self.warn(f"{layer.name}: reads Bank {BANK_NAME[in_bank]} but the previous layer wrote Bank "
                          f"{BANK_NAME[cur_bank]}; hardware toggling reads Bank {BANK_NAME[cur_bank]}", layer.line)
                in_bank = cur_bank
        else:
            in_bank = cur_bank
            auto.append("in")
        if publish:                                  # output heads write the output path, not a bank
            layer.auto_banks = auto
            return in_bank, None
        if "out_bank" in p:
            out_bank = p["out_bank"]
            if out_bank not in (0, 1):
                raise CompileError(f"{layer.name}: out_bank must be BANK_A or BANK_B", layer.line)
            if out_bank == in_bank:
                raise CompileError(f"{layer.name}: out_bank equals in_bank (Bank {BANK_NAME[in_bank]}); "
                                   "the ping-pong scheme writes the opposite bank", layer.line)
        else:
            out_bank = 1 - in_bank
            auto.append("out")
        layer.auto_banks = auto
        return in_bank, out_bank

    def _row(self, idx, kind, ins, outs, macs, cyc, ib, ob, fused, line):
        dst = "pub" if ob is None else BANK_NAME[ob]
        return {"layer": idx, "type": kind, "input": ins, "output": outs, "macs": macs, "cycles": cyc,
                "bank": f"{BANK_NAME[ib]}->{dst}", "fused": ", ".join(fused), "line": line}

    # ------------------------------------------------------------ report
    def build_report(self, clock_mhz=12.5):
        cyc, macs = self.estimated_cycles, self.total_macs
        dyn_scale = clock_mhz / HW["ref_clock_mhz"]
        pl_dyn = HW["pl_dynamic_w_at_ref"] * dyn_scale
        lat_s = cyc / (clock_mhz * 1e6)
        dsp_used = HW["dsp_mac"] + HW["dsp_requant"]
        return {
            "toolchain_version": TOOLCHAIN_VERSION,
            "clock_mhz": clock_mhz,
            "instruction_count": None,
            "num_classes": self.num_classes,
            "total_mac_ops": macs,
            "estimated_clock_cycles": cyc,
            "latency_ms": round(lat_s * 1e3, 3),
            "latency_ms_at_12_5mhz": round(cyc / 12.5e6 * 1e3, 3),
            "latency_ms_at_25mhz": round(cyc / 25e6 * 1e3, 3),
            "latency_ms_at_50mhz": round(cyc / 50e6 * 1e3, 3),
            "peak_gops": round(HW["macs"] * (4 if self.m4_used else 1) * 2 * clock_mhz / 1e3, 3),
            "sustained_gops": round(macs * 2 / lat_s / 1e9, 4) if cyc else 0.0,
            "mac_utilization_pct": round(100.0 * macs / (cyc * HW["macs"] + self.m4_extra_capacity), 2) if cyc else 0.0,
            "dsp48_used": dsp_used,
            "dsp48_total": HW["dsp_total"],
            "dsp48_utilization_pct": round(100.0 * dsp_used / HW["dsp_total"], 1),
            "dsp48_breakdown": {"systolic_macs": HW["dsp_mac"], "requantizers": HW["dsp_requant"],
                                "pooling_gap": 0},
            "lut_used": HW["lut_used"], "lut_total": HW["lut_total"],
            "bram36_used": HW["bram36_used"], "bram36_total": HW["bram36_total"],
            "pl_dynamic_power_w": round(pl_dyn, 3),
            "pl_static_power_w": HW["pl_static_w"],
            "pl_total_power_w": round(pl_dyn + HW["pl_static_w"], 3),
            "board_power_w": round(pl_dyn + HW["pl_static_w"] + HW["ps_w"], 3),
            "energy_per_inference_mj": round((pl_dyn + HW["pl_static_w"]) * lat_s * 1e3, 4),
            "power_model": (f"Vivado estimate {HW['pl_dynamic_w_at_ref']} W PL dynamic at {HW['ref_clock_mhz']} MHz, "
                            "scaled linearly with clock; static and PS from the same report. "
                            "Rerun Vivado power analysis for signoff numbers."),
            "cycle_model": "per tile: 1 clear + 5 x k_chunks + 2 drain, x output passes; M4 layers: /4; dense: 1 + 5 x k_chunks + 4 (estimate)",
            "bram_bank_capacity_rows": HW["bank_rows"],
            "max_feature_map_rows": self.max_rows,
            "bram_utilization_pct": round(100.0 * self.max_rows / HW["bank_rows"], 1),
            "layers": self.layer_reports,
            "warnings": self.warnings,
        }

    # ------------------------------------------------------------ driver
    def compile_source(self, c_code, clock_mhz=12.5):
        """In-memory compile: returns (report, asm_text, words, meta)."""
        self.parse_c_source(c_code)
        asm = self.generate_assembly()
        try:
            words, meta, _ = protensv_asm.assemble(asm)
        except protensv_asm.AsmError as e:
            raise CompileError(f"internal assembler error: {e}")
        report = self.build_report(clock_mhz)
        report["instruction_count"] = len(words)
        if len(words) > protensv_asm.MAX_INSTR:
            self.warn(f"{len(words)} instructions exceed the 1024-word instruction BRAM")
        return report, asm, words, meta

    def compile_file(self, c_filepath, output_dir=None, clock_mhz=12.5):
        """Full pipeline: .c -> .s -> .hex + .json + _report.json. Returns (report, asm, words)."""
        if not os.path.exists(c_filepath):
            raise FileNotFoundError(f"Source file not found: {c_filepath}")
        with open(c_filepath, "r", encoding="utf-8", errors="replace") as f:
            c_code = f.read()
        base = os.path.splitext(os.path.basename(c_filepath))[0]
        output_dir = output_dir or os.path.dirname(os.path.abspath(c_filepath))
        os.makedirs(output_dir, exist_ok=True)

        report, asm, words, meta = self.compile_source(c_code, clock_mhz)
        paths = {ext: os.path.join(output_dir, base + ext) for ext in (".s", ".hex", ".json", "_report.json")}
        with open(paths[".s"], "w", encoding="utf-8", newline="\n") as f:
            f.write(asm)
        protensv_asm.write_hex(words, paths[".hex"])
        with open(paths[".json"], "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        report.update(source_file=c_filepath, asm_file=paths[".s"], hex_file=paths[".hex"])
        with open(paths["_report.json"], "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report, asm, words


def format_report(r):
    lines = [f"Instructions      : {r['instruction_count']}",
             f"Total MACs        : {r['total_mac_ops']:,}",
             f"Estimated cycles  : {r['estimated_clock_cycles']:,}",
             f"Latency           : {r['latency_ms']} ms @ {r['clock_mhz']} MHz",
             f"MAC utilization   : {r['mac_utilization_pct']} %  (sustained {r['sustained_gops']} / peak {r['peak_gops']} GOPS)",
             f"DSP48E1           : {r['dsp48_used']} / {r['dsp48_total']} ({r['dsp48_utilization_pct']} %)",
             f"PL power (est.)   : {r['pl_dynamic_power_w']} W dynamic + {r['pl_static_power_w']} W static",
             f"Energy/inference  : {r['energy_per_inference_mj']} mJ (PL)",
             f"BRAM bank rows    : {r['max_feature_map_rows']} / {r['bram_bank_capacity_rows']}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="ProTENS-V C-to-Microcode Compiler " + TOOLCHAIN_VERSION)
    ap.add_argument("source", help="input C model (.c)")
    ap.add_argument("-o", "--output-dir", default=None)
    ap.add_argument("--clock", type=float, default=12.5, help="fabric clock in MHz (default 12.5)")
    a = ap.parse_args()
    try:
        c = ProTENSVCompiler()
        report, _, words = c.compile_file(a.source, a.output_dir, a.clock)
    except (CompileError, FileNotFoundError) as e:
        sys.exit(f"protensv_cc: error: {e}")
    for w in report["warnings"]:
        print(f"warning: {w}")
    print(f"OK: {report['asm_file']}  ->  {report['hex_file']}")
    print(format_report(report))


if __name__ == "__main__":
    main()
