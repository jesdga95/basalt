#!/usr/bin/env python3
"""The loads a programmatic dependent issues before its grid dependency wait, checked in the built SASS.

A kernel launched with programmatic dependent launch (include/basalt/kernels/pdl.hpp) may start while the kernel before
it is still running: before pdl_wait() it may read only data no kernel in flight writes (weights, tables, a plan
written before the chain).  The source order is not enough: nvcc may hoist a load through a `const T* __restrict__`
pointer (ld.global.nc, SASS LDG.E*.CONSTANT) above griddepcontrol.wait (SASS ACQBULK), so the kernel reads its
producer's buffer before the producer is done.

For every function with an ACQBULK this finds the LDG*.CONSTANT loads reachable from the entry without passing one,
traces each address back to the kernel parameters it is computed from (p+N: the parameter bytes at offset N; sym: a
__device__ table) and checks them against tools/pdl_order.allow.  A new kernel, a hoisted load or a changed signature
fails until it is audited and listed.

usage: check_pdl_order.py [--allow FILE] [--cuobjdump PATH] [--jobs N] [--list] PATH...
PATH: a build directory (its *.cu.o objects) or object/executable files with device code.
"""
import argparse
import bisect
import functools
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor

INS = re.compile(r'/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;')
CBANK = re.compile(r'c\[(0x[0-9a-f]+)\]\[(0x[0-9a-f]+)\]')
REG = re.compile(r'\b(U?R)(\d+)\b')
PARAM_BASE = 0x380   # the first kernel parameter's offset in constant bank 0 (sm_120, sm_121)
NO_DEST = ('ST', 'RED', 'BRA', 'EXIT', 'BAR', 'CCTL', 'ISETP', 'FSETP', 'DSETP', 'HSETP', 'BSSY', 'BSYNC', 'DEPBAR',
           'WARPSYNC', 'RET', 'CALL', 'NOP', 'PLOP3', 'UISETP', 'ACQBULK', 'MEMBAR', 'ERRBAR', 'SYNCS', 'BREAK', 'YIELD')


def family(demangled):
    """The kernel's qualified name without template arguments, parameters or anonymous namespaces."""
    s = demangled.replace('(anonymous namespace)::', '')
    out, depth = [], 0
    for c in s:
        if c == '<':
            depth += 1
        elif c == '>':
            depth -= 1
        elif depth == 0:
            out.append(c)
    s = ''.join(out)
    s = s.split('(')[0]
    return s.replace('void ', '').strip()


def strip_pred(i):
    return re.sub(r'^@!?U?P\w+\s+', '', i)


def split_ins(i):
    body = strip_pred(i)
    op, _, args = body.partition(' ')
    parts = [p.strip() for p in args.split(',')] if args else []
    if op.startswith(NO_DEST) or op.startswith('LDGSTS'):
        return op, None, parts
    return op, (parts[0] if parts else None), parts[1:]


def width(op):
    if '.128' in op:
        return 4
    if '.64' in op or 'WIDE' in op:
        return 2
    return 1


class Tracer:
    """The parameter offsets and tables a register's value is computed from, per function (definitions indexed)."""

    def __init__(self, ins):
        self.ops, self.srcs, self.defs, self.memo = [], [], {}, {}
        for j, (_, i) in enumerate(ins):
            op, dest, srcs = split_ins(i)
            self.ops.append(op)
            self.srcs.append(', '.join(srcs))
            dm = REG.match(dest.lstrip('-|')) if dest else None
            if dm:
                for r in range(int(dm.group(2)), int(dm.group(2)) + width(op)):
                    self.defs.setdefault((dm.group(1), r), []).append(j)

    def before(self, k, reg, depth=0):
        """reg's roots as instruction k reads it."""
        m = REG.fullmatch(reg)
        if not m or depth > 64:
            return frozenset()
        d = self.defs.get((m.group(1), int(m.group(2))), [])
        x = bisect.bisect_left(d, k) - 1
        if x < 0:
            return frozenset()
        j = d[x]
        key = (j, reg)
        if key not in self.memo:
            self.memo[key] = frozenset()   # a definition reached again while it is traced adds nothing
            self.memo[key] = self.at(j, depth)
        return self.memo[key]

    def at(self, j, depth):
        op, src = self.ops[j], self.srcs[j]
        out = set()
        for bank, off in CBANK.findall(src):
            o = int(off, 16)
            if bank != '0x0':
                out.add('sym')
            elif o >= PARAM_BASE:
                out.add('p+%d' % (o - PARAM_BASE))
        if op.startswith(('LDG', 'LD.', 'LDS', 'LDL')):
            am = re.search(r'\[(U?R\d+)', src)
            if am and not op.startswith(('LDS', 'LDL')):
                out |= self.before(j, am.group(1), depth + 1)   # a pointer loaded from memory
            return frozenset(out)
        # IMAD.WIDE multiplies two 32-bit inputs and adds a 64-bit operand. The high
        # halves of the multiplicands are unrelated registers, not address inputs.
        for i, operand in enumerate(src.split(', ')):
            pair = width(op) == 2 and (not op.startswith(('IMAD.WIDE', 'UIMAD.WIDE')) or i == 2)
            for rk, rnum in REG.findall(operand):
                out |= self.before(j, rk + rnum, depth + 1)
                if pair:
                    out |= self.before(j, '%s%d' % (rk, int(rnum) + 1), depth + 1)
        return frozenset(out)


def pre_wait_loads(ins):
    """The LDG*.CONSTANT instructions reachable from the entry without passing an ACQBULK: (index, whether an ACQBULK
    can still follow)."""
    at = {a: k for k, (a, _) in enumerate(ins)}
    n = len(ins)
    succ = [[] for _ in range(n)]
    for k, (_, i) in enumerate(ins):
        body = strip_pred(i)
        op = body.split(' ')[0]
        tm = re.search(r'\b(0x[0-9a-f]+)\s*$', body)
        if op.startswith(('BRA', 'CALL', 'BREAK', 'WARPSYNC')) and tm and int(tm.group(1), 16) in at:
            succ[k].append(at[int(tm.group(1), 16)])
        if not (op.startswith(('BRA', 'EXIT', 'RET', 'BRX', 'JMX', 'KILL')) and not i.startswith('@')) and k + 1 < n:
            succ[k].append(k + 1)
    reach, stack = [False] * n, [0]
    while stack:
        k = stack.pop()
        if reach[k]:
            continue
        reach[k] = True
        if 'ACQBULK' not in ins[k][1]:
            stack.extend(succ[k])
    pred = [[] for _ in range(n)]
    for k in range(n):
        for j in succ[k]:
            pred[j].append(k)
    waits, stack = [False] * n, [k for k in range(n) if 'ACQBULK' in ins[k][1]]
    while stack:
        k = stack.pop()
        if not waits[k]:
            waits[k] = True
            stack.extend(pred[k])
    return [(k, waits[k]) for k in range(n) if reach[k] and 'LDG' in ins[k][1] and '.CONSTANT' in ins[k][1]]


def scan_function(name, lines):
    if not any('ACQBULK' in l for l in lines):
        return None
    ins = []
    for l in lines:
        m = INS.search(l)
        if m:
            ins.append((int(m.group(1), 16), m.group(2)))
    tr = Tracer(ins)
    found = []
    for k, waits in pre_wait_loads(ins):
        am = re.search(r'\]\[(U?R\d+)', ins[k][1]) or re.search(r'\[(U?R\d+)', ins[k][1])
        r = tr.before(k, am.group(1)) if am else set()
        found.append((ins[k][0], frozenset(r) if r else frozenset({'?'}), waits))
    return found


def scan_file(path, cuobjdump):
    """(mangled name, architecture, [(address, roots, whether a wait can follow)]) for every PDL function in the file's SASS with loads before its wait."""
    proc = subprocess.Popen([cuobjdump, '-sass', path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding='utf-8', errors='replace')
    err_chunks = []
    err_thread = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True)
    err_thread.start()
    results, name, lines, arch = [], None, [], 'unknown'

    def flush():
        if name is not None:
            r = scan_function(name, lines)
            if r:
                results.append((name, arch, r))

    try:
        for line in proc.stdout:
            if line.startswith('arch = '):
                flush()
                name, lines, arch = None, [], line.partition('=')[2].strip()
            elif 'Function : ' in line:
                flush()
                name, lines = line.split('Function : ')[1].strip(), []
            elif name is not None:
                lines.append(line)
        flush()
        proc.wait()
    finally:
        proc.stdout.close()
        err_thread.join()
        proc.stderr.close()
    if proc.returncode != 0:
        msg = ''.join(err_chunks).strip() or 'exit status %d' % proc.returncode
        raise RuntimeError('%s failed on %s: %s' % (cuobjdump, path, msg))
    return results


def load_allow(path):
    rules = []
    with open(path, encoding='utf-8') as f:
        for raw in f:
            line = raw.split('#', 1)[0].strip()
            if not line:
                continue
            fam, _, allowed = line.partition(' ')
            rules.append((re.compile(fam + r'\Z'), set(a.strip() for a in allowed.split(',') if a.strip())))
    return rules


def demangle(names):
    try:
        out = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True, check=True).stdout
        return out.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return list(names)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--allow', default=os.path.join(here, 'pdl_order.allow'))
    ap.add_argument('--cuobjdump', default='cuobjdump')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--list', action='store_true', help='print every family with its pre-wait load roots')
    a = ap.parse_args()
    files = []
    for p in a.paths:
        if os.path.isdir(p):
            for d, _, fs in os.walk(p):
                files += [os.path.join(d, f) for f in fs if f.endswith('.cu.o')]
        else:
            files.append(p)
    if not files:
        print('check_pdl_order: no objects with device code under %s' % ' '.join(a.paths), file=sys.stderr)
        return 1
    files.sort()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        per_file = ex.map(functools.partial(scan_file, cuobjdump=a.cuobjdump), files)
        # The same symbol can have different loads in each cubin, even within one object.
        scans = [(path, name, arch, loads) for path, res in zip(files, per_file) for name, arch, loads in res]
    names = sorted({name for _, name, _, _ in scans})
    if not names:   # no SASS at all (cuobjdump missing, objects without device code) passes nothing
        print('check_pdl_order: no function with a load before ACQBULK in %d file(s): is %s working?' %
              (len(files), a.cuobjdump), file=sys.stderr)
        return 1
    fams = dict(zip(names, (family(d) for d in demangle(names))))
    if a.list:
        seen = {}
        for _, n, _, loads in scans:
            seen.setdefault(fams[n], set()).update(*(r for _, r, _ in loads))
        for fam in sorted(seen):
            print(fam, ','.join(sorted(seen[fam])))
        return 0
    rules = load_allow(a.allow)
    bad = 0
    for path, n, arch, loads in scans:
        allowed = set()
        for rx, al in rules:
            if rx.match(fams[n]):
                allowed |= al
        for addr, r, waits in loads:
            if not waits and 'plain' in allowed:   # the path of a plain launch
                continue
            if not r <= allowed:
                bad += 1
                print('%s: load at /*%04x*/ before ACQBULK reads %s (allowed: %s)' %
                      (fams[n], addr, ','.join(sorted(r)), ','.join(sorted(allowed)) or 'nothing'), file=sys.stderr)
                print('    %s [%s] %s' % (path, arch, n), file=sys.stderr)
    if bad:
        print('check_pdl_order: %d load(s) before the grid dependency wait not in %s: read producer data after '
              'pdl_wait() without __restrict__, or list the audited weights' % (bad, a.allow), file=sys.stderr)
        return 1
    print('check_pdl_order: %d PDL function instances with loads before the wait, every one audited' % len(scans))
    return 0


if __name__ == '__main__':
    sys.exit(main())
