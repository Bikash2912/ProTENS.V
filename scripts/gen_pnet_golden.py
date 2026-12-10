#!/usr/bin/env python3
"""
gen_pnet_golden.py -- software golden of the MTCNN P-Net on cascade.hex.  Python stdlib only.

FIXED: pnet.pt stores every weight with Fortran-order strides, e.g. conv1 (1,10,30,90).
       The previous version read them as contiguous, which scrambled all five weight
       tensors (677 of 729 cells "detected" a face, offsets up to 6.4).

Writes, for --act prelu (default, how pnet.pt was trained) or relu (what the microcode can do):
  hex_packages/pnet_golden.hex   729 lines (27x27, gy*27+gx), scale 1 only
       {margin, dx1, dy1, dx2, dy2}                        signed 16-bit Q8.8
  hex_packages/pnet_pyramid.hex  one line per pyramid scale (8 x 16 bit)
       {n, gy, gx, margin, dx1, dy1, dx2, dy2}             n = image side after resize,
       winning cell of that scale; box = (2*g .. 2*g+12 + d*12) * 64/n
Usage: python gen_pnet_golden.py [--act prelu|relu] [--pkg <ProTENS-V_V3.0 dir>]
"""
import argparse, collections, itertools, math, pickle, struct
from pathlib import Path

SCALES = (64, 45, 32, 24, 20, 18, 16, 15, 14, 13, 12)      # ~0.7 pyramid, denser at the coarse end


def load_legacy_pt(path):
    """Legacy torch.save file -> {name: (shape, flat C-order list)}; honours tensor strides."""
    f = open(path, 'rb')

    class U(pickle.Unpickler):
        st = {}
        def find_class(s, m, n):
            if n in ('_rebuild_tensor_v2', '_rebuild_tensor'):
                return lambda st, off, size, stride, *a: (st, off, tuple(size), tuple(stride))
            if n == '_rebuild_parameter': return lambda d, *a: d
            if n == 'OrderedDict': return collections.OrderedDict
            if n.endswith('Storage'): return n
            raise pickle.UnpicklingError('refusing to load %s.%s' % (m, n))
        def persistent_load(s, pid): return U.st.setdefault(pid[2], [pid[1], None])

    for _ in range(3): U(f).load()                          # magic, protocol, sys_info
    obj = U(f).load()
    for k in U(f).load():
        n = struct.unpack('<q', f.read(8))[0]
        c = {'F': 'f', 'L': 'q', 'D': 'd'}[str(U.st[k][0])[0]]
        U.st[k][1] = struct.unpack('<%d%s' % (n, c), f.read(n * struct.calcsize(c)))
    out = {}
    for name, (st, off, size, stride) in obj.items():
        out[name] = (size, [st[1][off + sum(i * s for i, s in zip(ix, stride))]
                            for ix in itertools.product(*map(range, size))])
    return out


def conv(sd, x, name):
    (co, ci, k, _), w = sd[name + '.weight']; b = sd[name + '.bias'][1]
    H = len(x[0]) - k + 1; out = []
    for o in range(co):
        acc = [[b[o]] * H for _ in range(H)]
        for c, i, j in itertools.product(range(ci), range(k), range(k)):
            v = w[((o * ci + c) * k + i) * k + j]
            for r in range(H):
                a = acc[r]; src = x[c][r + i]
                for q in range(H): a[q] += src[q + j] * v
        out.append(acc)
    return out


def pool(x):                                                # 2x2 / s2, ceil_mode like MTCNN
    n = len(x[0]); H = (n + 1) // 2
    return [[[max(p[a][b] for a in (2*r, 2*r+1) for b in (2*q, 2*q+1) if a < n and b < n)
              for q in range(H)] for r in range(H)] for p in x]


def act(sd, x, name, mode):
    sl = sd[name + '.weight'][1]
    return [[[v if v > 0 else (v * sl[c] if mode == 'prelu' else 0.0) for v in r] for r in p]
            for c, p in enumerate(x)]


def area_resize(p, n):
    f = 64 / n; out = []
    for r in range(n):
        row = []
        for c in range(n):
            t = w = 0.0
            for y in range(int(r * f), min(64, math.ceil((r + 1) * f))):
                wy = min(y + 1, (r + 1) * f) - max(y, r * f)
                for x in range(int(c * f), min(64, math.ceil((c + 1) * f))):
                    k = wy * (min(x + 1, (c + 1) * f) - max(x, c * f)); t += p[y][x] * k; w += k
            row.append(t / w)
        out.append(row)
    return out


def pnet(sd, planes, mode):
    x = [[[(v - 127.5) * 0.0078125 for v in r] for r in p] for p in planes]
    y = pool(act(sd, conv(sd, x, 'conv1'), 'prelu1', mode))
    y = act(sd, conv(sd, y, 'conv2'), 'prelu2', mode)
    y = act(sd, conv(sd, y, 'conv3'), 'prelu3', mode)
    lg, rg = conv(sd, y, 'conv4_1'), conv(sd, y, 'conv4_2'); H = len(lg[0])
    return H, [[lg[1][a][b] - lg[0][a][b]] + [rg[i][a][b] for i in range(4)]
               for a in range(H) for b in range(H)]


def q88(v): return max(-32768, min(32767, round(v * 256.0))) & 0xFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--act', choices=['prelu', 'relu'], default='prelu')
    ap.add_argument('--pkg', default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args(); pkg = Path(a.pkg); hexd = pkg / 'hex_packages'
    sd = load_legacy_pt(pkg / 'pnet.pt')
    ws = [int(l, 16) for l in open(hexd / 'cascade.hex') if l.strip()]
    assert len(ws) == 4096, 'cascade.hex must have 4096 words'
    planes = [[[(ws[r * 64 + c] >> s) & 255 for c in range(64)] for r in range(64)] for s in (24, 16, 8)]
    pyr = []
    for n in SCALES:
        H, g = pnet(sd, planes if n == 64 else [area_resize(p, n) for p in planes], a.act)
        k = max(range(H * H), key=lambda i: g[i][0])
        pyr.append([n, k // H, k % H] + [q88(v) for v in g[k]])
        if n == 64:
            assert H == 27
            with open(hexd / 'pnet_golden.hex', 'w', newline='\n') as f:
                for t in g: f.write(''.join('%04X' % q88(v) for v in t) + '\n')
            print('scale 1: %d/729 cells > 0.5' % sum(t[0] > 0 for t in g))
        w = 12 * 64 / n; x, y = 2 * (k % H) * 64 / n, 2 * (k // H) * 64 / n; d = g[k][1:]
        print('%-5s n=%-2d P=%.4f cell=(%d,%d) box=[%.1f %.1f %.1f %.1f]' % (a.act, n, 1 / (1 + math.exp(-g[k][0])),
              k // H, k % H, x + d[0] * w, y + d[1] * w, x + w + d[2] * w, y + w + d[3] * w))
    with open(hexd / 'pnet_pyramid.hex', 'w', newline='\n') as f:
        for t in pyr: f.write(''.join('%04X' % v for v in t) + '\n')
    print('wrote pnet_golden.hex and pnet_pyramid.hex (act=%s)' % a.act)


if __name__ == '__main__':
    main()
