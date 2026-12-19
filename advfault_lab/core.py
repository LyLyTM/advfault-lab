"""Exact small-scale simulation of adversarial fault tolerance.

Reference: Gay & Granha Jeronimo, "Fault-Tolerant Quantum Computation with
a Constant Fraction of Adversarial Errors", arXiv:2612.29299 (2026): a
Clifford-Toffoli circuit on L qubits with t Toffoli gates has an exact
encoded simulation on N <= (1+eps)L physical qubits, depth
eps^{-O(1)}(L+t), tolerating a fault budget of eps^{O(1)} N at the input
and in every layer, against an adaptive, coherent adversary with quantum
memory (encoded inputs, ideal final decoding, free noiseless classical
computation).

This module studies the opposite end of the scale, exactly: small codes
where every Pauli error can be enumerated, so the adversarial budget
(worst case over fault patterns of a given weight) can be compared
against random noise of the same weight, against adaptive and coherent
adversaries, and against the scaling laws that decide whether the
tolerable fraction stays constant as the computer grows.

Pauli errors are (x, z) bitmask pairs; phases are ignored except in the
coherent-adversary section, where amplitudes are kept.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Pauli errors and stabilizer codes
# ----------------------------------------------------------------------

def weight(err):
    x, z = err
    return bin(x | z).count("1")


def mul(a, b):
    return (a[0] ^ b[0], a[1] ^ b[1])


def commutes(a, b):
    """True iff Paulis a, b commute (symplectic inner product even)."""
    return (bin(a[0] & b[1]).count("1") + bin(a[1] & b[0]).count("1")) % 2 == 0


def pauli_at(n, i, kind):
    if kind == "X":
        return (1 << i, 0)
    if kind == "Z":
        return (0, 1 << i)
    if kind == "Y":
        return (1 << i, 1 << i)
    raise ValueError(kind)


def pauli_string(n, spec):
    """spec like 'XZZXI' (leftmost = qubit 0)."""
    x = z = 0
    for i, c in enumerate(spec):
        if c in "XY":
            x |= 1 << i
        if c in "ZY":
            z |= 1 << i
    return (x, z)


def all_errors(n, max_w=None):
    """All Pauli errors on n qubits with weight <= max_w (default all)."""
    if max_w is None:
        max_w = n
    out = []
    for w in range(max_w + 1):
        for sites in itertools.combinations(range(n), w):
            for kinds in itertools.product("XYZ", repeat=w):
                x = z = 0
                for i, c in zip(sites, kinds):
                    if c in "XY":
                        x |= 1 << i
                    if c in "ZY":
                        z |= 1 << i
                out.append((x, z))
    return out


def _gf2_solve(rows, rhs, nvars):
    """Solve rows . v = rhs over GF(2); return one solution or None."""
    mat = [row | (b << nvars) for row, b in zip(rows, rhs)]
    pivots = []
    r = 0
    for c in range(nvars):
        piv = next((i for i in range(r, len(mat)) if (mat[i] >> c) & 1), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        for i in range(len(mat)):
            if i != r and ((mat[i] >> c) & 1):
                mat[i] ^= mat[r]
        pivots.append(c)
        r += 1
    for row in mat:
        if row & ((1 << nvars) - 1) == 0 and (row >> nvars) & 1:
            return None
    sol = 0
    for i, c in enumerate(pivots):
        if (mat[i] >> nvars) & 1:
            sol |= 1 << c
    return sol


@dataclass
class Code:
    name: str
    n: int
    stabilizers: list          # list of (x, z)
    logical_x: list            # one per logical qubit
    logical_z: list

    @property
    def k(self):
        return len(self.logical_x)

    def syndrome(self, err):
        s = 0
        for i, g in enumerate(self.stabilizers):
            if not commutes(err, g):
                s |= 1 << i
        return s

    def logical_class(self, err):
        """(x-flips, z-flips): commutation of err with logical Z / X ops.

        Two errors with the same syndrome and logical class differ by a
        stabilizer; the class is the logical Pauli the error applies.
        """
        xf = 0
        zf = 0
        for j in range(self.k):
            if not commutes(err, self.logical_z[j]):
                xf |= 1 << j
            if not commutes(err, self.logical_x[j]):
                zf |= 1 << j
        return (xf, zf)

    def is_stabilizer(self, err):
        rows = [g[0] | (g[1] << self.n) for g in self.stabilizers]
        rhs = []
        # err in row space: solve sum c_i g_i = err over GF(2)^{2n}
        mat_rows = []
        for bit in range(2 * self.n):
            row = 0
            for i, g in enumerate(self.stabilizers):
                vec = g[0] | (g[1] << self.n)
                if (vec >> bit) & 1:
                    row |= 1 << i
            mat_rows.append(row)
            rhs.append(((err[0] | (err[1] << self.n)) >> bit) & 1)
        return _gf2_solve(mat_rows, rhs, len(self.stabilizers)) is not None

    def distance(self, max_w=None):
        """Exact distance: min weight of a nontrivial logical operator."""
        if max_w is None:
            max_w = self.n
        for w in range(1, max_w + 1):
            for err in all_errors(self.n, w):
                if weight(err) != w:
                    continue
                if self.syndrome(err) == 0 and self.logical_class(err) != (0, 0):
                    return w
        return None

    def check(self):
        """Sanity: stabilizers commute, logicals pair up correctly."""
        for a, b in itertools.combinations(self.stabilizers, 2):
            assert commutes(a, b), self.name
        for lx in self.logical_x:
            assert all(commutes(lx, g) for g in self.stabilizers)
        for lz in self.logical_z:
            assert all(commutes(lz, g) for g in self.stabilizers)
        for i in range(self.k):
            for j in range(self.k):
                assert commutes(self.logical_x[i], self.logical_z[j]) == (i != j)
        return True


def steane_code():
    rows = [(0, 1, 0, 1, 0, 1, 0), (0, 0, 1, 1, 0, 0, 1), (0, 0, 0, 0, 1, 1, 1)]
    # standard Hamming parity rows on qubits 0..6 (columns 001..111 style)
    cols = [0b001, 0b010, 0b011, 0b100, 0b101, 0b110, 0b111]
    stab = []
    for bit in range(3):
        mask = sum(1 << i for i, c in enumerate(cols) if (c >> bit) & 1)
        stab.append((mask, 0))
        stab.append((0, mask))
    full = (1 << 7) - 1
    return Code("Steane [[7,1,3]]", 7, stab, [(full, 0)], [(0, full)])


def shor_code():
    stab = []
    for block in range(3):
        base = 3 * block
        stab.append((0, (1 << base) | (1 << (base + 1))))
        stab.append((0, (1 << (base + 1)) | (1 << (base + 2))))
    stab.append((((1 << 0) | (1 << 1) | (1 << 2) |
                  (1 << 3) | (1 << 4) | (1 << 5)), 0))
    stab.append((((1 << 3) | (1 << 4) | (1 << 5) |
                  (1 << 6) | (1 << 7) | (1 << 8)), 0))
    lx = ((1 << 9) - 1, 0)
    lz = (0, sum(1 << (3 * b) for b in range(3)))          # Z on one per block
    return Code("Shor [[9,1,3]]", 9, stab, [lx], [lz])


def five_qubit_code():
    gens = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    stab = [pauli_string(5, g) for g in gens]
    return Code("[[5,1,3]]", 5, stab,
                [pauli_string(5, "XXXXX")], [pauli_string(5, "ZZZZZ")])


def repetition_code(n, kind="X"):
    """Bit-flip (kind X: corrects X errors) or phase-flip repetition."""
    stab = []
    for i in range(n - 1):
        m = (1 << i) | (1 << (i + 1))
        stab.append((0, m) if kind == "X" else (m, 0))
    full = (1 << n) - 1
    if kind == "X":
        return Code(f"repetition-X n={n}", n, stab, [(full, 0)], [(0, 1)])
    return Code(f"repetition-Z n={n}", n, stab, [(1, 0)], [(0, full)])


def toric_code(L):
    """Toric code on L x L lattice, n = 2L^2, k = 2, d = L."""
    def h(x, y):   # horizontal edge
        return 2 * ((y % L) * L + (x % L))
    def v(x, y):   # vertical edge
        return 2 * ((y % L) * L + (x % L)) + 1
    stab = []
    for x in range(L):
        for y in range(L):
            # star (X) at vertex (x, y)
            m = (1 << h(x, y)) | (1 << h(x - 1, y)) | (1 << v(x, y)) | (1 << v(x, y - 1))
            stab.append((m, 0))
            # plaquette (Z) with lower-left corner (x, y)
            m = (1 << h(x, y)) | (1 << h(x, y + 1)) | (1 << v(x, y)) | (1 << v(x + 1, y))
            stab.append((0, m))
    # drop two dependent generators (product of all stars / plaquettes = I)
    stab = stab[:-2]
    lx1 = (sum(1 << h(0, y) for y in range(L)), 0)   # dual cycle
    lz1 = (0, sum(1 << h(x, 0) for x in range(L)))   # primal cycle
    lx2 = (sum(1 << v(x, 0) for x in range(L)), 0)
    lz2 = (0, sum(1 << v(0, y) for y in range(L)))
    return Code(f"toric L={L}", 2 * L * L, stab, [lx1, lx2], [lz1, lz2])


def bicycle_code(m, a_shifts, b_shifts, seed_name="bicycle"):
    """CSS bicycle code: Hx = [A | B], Hz = [B^T | A^T], circulant blocks."""
    def circ(shifts):
        rows = []
        for i in range(m):
            row = 0
            for s in shifts:
                row |= 1 << ((i + s) % m)
            rows.append(row)
        return rows
    A, B = circ(a_shifts), circ(b_shifts)
    def transpose(rows):
        out = [0] * m
        for i, row in enumerate(rows):
            for j in range(m):
                if (row >> j) & 1:
                    out[j] |= 1 << i
        return out
    At, Bt = transpose(A), transpose(B)
    stab = []
    for i in range(m):
        stab.append(((A[i] | (B[i] << m)), 0))
    for i in range(m):
        stab.append((0, (Bt[i] | (At[i] << m))))
    # logicals: find via nullspace of the full check matrix
    code = Code(seed_name, 2 * m, stab, [], [])
    lx, lz = _find_logicals(code)
    code.logical_x, code.logical_z = lx, lz
    return code


def _nullspace_basis(rows, nvars):
    """Basis of {v : rows . v = 0} over GF(2), as ints."""
    mat = list(rows)
    pivots = []
    r = 0
    for c in range(nvars):
        piv = next((i for i in range(r, len(mat)) if (mat[i] >> c) & 1), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        for i in range(len(mat)):
            if i != r and ((mat[i] >> c) & 1):
                mat[i] ^= mat[r]
        pivots.append(c)
        r += 1
    free = [c for c in range(nvars) if c not in pivots]
    basis = []
    for f in free:
        v = 1 << f
        for i, c in enumerate(pivots):
            if (mat[i] >> f) & 1:
                v |= 1 << c
        basis.append(v)
    return basis


def _find_logicals(code):
    """Logical X/Z bases from the centralizer modulo stabilizers."""
    n = code.n
    # X-type logicals: x with Hz . x = 0 (commute with Z stabilizers),
    # modulo row space of Hx.  Z-type dual.
    hz_rows = [g[1] for g in code.stabilizers if g[0] == 0]
    hx_rows = [g[0] for g in code.stabilizers if g[1] == 0]
    def quotient(basis, rows):
        kept = []
        span = list(rows)
        for v in basis:
            # reduce v by span (row-echelon via repeated pivot elimination)
            w = v
            for row in sorted(span, reverse=True):
                piv = row.bit_length() - 1
                if (w >> piv) & 1:
                    w ^= row
            if w:
                kept.append(v)
                span.append(w)
        return kept
    lx_masks = quotient(_nullspace_basis(hz_rows, n), hx_rows)
    lz_masks = quotient(_nullspace_basis(hx_rows, n), hz_rows)
    # pair them up by symplectic Gram-Schmidt
    pairs_x, pairs_z = [], []
    pool_z = list(lz_masks)
    for xm in lx_masks:
        for i, zm in enumerate(pool_z):
            if bin(xm & zm).count("1") % 2 == 1:
                pairs_x.append((xm, 0))
                pairs_z.append((0, zm))
                pool_z.pop(i)
                break
    return pairs_x, pairs_z


# ----------------------------------------------------------------------
# Decoders and the adversarial budget
# ----------------------------------------------------------------------

class MinWeightDecoder:
    """Correction = a minimum-weight error with the observed syndrome."""

    def __init__(self, code, max_w=None):
        self.code = code
        self.table = {}
        limit = code.n if max_w is None else max_w
        for w in range(limit + 1):
            for err in all_errors(code.n, w):
                if weight(err) != w:
                    continue
                s = code.syndrome(err)
                if s not in self.table:
                    self.table[s] = err
            if len(self.table) == 2 ** len(code.stabilizers):
                break

    def correct(self, syndrome):
        return self.table.get(syndrome, (0, 0))

    def succeeds(self, err):
        corr = self.correct(self.code.syndrome(err))
        return self.code.logical_class(mul(err, corr)) == (0, 0)


class MLDecoder:
    """Exact maximum-likelihood coset decoder for depolarizing noise."""

    def __init__(self, code, p):
        self.code = code
        best = {}
        for err in all_errors(code.n):
            w = weight(err)
            prob = (p / 3) ** w * (1 - p) ** (code.n - w)
            key = (code.syndrome(err), code.logical_class(err))
            best[key] = best.get(key, 0.0) + prob
        self.table = {}
        by_syn = defaultdict(dict)
        for (s, cls), prob in best.items():
            by_syn[s][cls] = prob
        for s, classes in by_syn.items():
            self.table[s] = max(classes, key=classes.get)
        self._mw = MinWeightDecoder(code)

    def succeeds(self, err):
        # succeeds iff the ML-chosen class equals the error's true class
        return self.table[self.code.syndrome(err)] == self.code.logical_class(err)


def failing_counts(code, decoder, max_w):
    """For each weight w: (number of errors, number the decoder fails)."""
    out = {}
    for w in range(max_w + 1):
        tot = fail = 0
        for err in all_errors(code.n, w):
            if weight(err) != w:
                continue
            tot += 1
            if not decoder.succeeds(err):
                fail += 1
        out[w] = (tot, fail)
    return out


def adversarial_budget(code, decoder, max_w=None):
    """Largest f such that EVERY error of weight <= f is corrected.

    This is the per-layer fault budget an adversary with full knowledge
    of the code and decoder cannot break; one more fault and the
    adversary wins by choosing a failing pattern.
    """
    if max_w is None:
        max_w = code.n
    for w in range(max_w + 1):
        for err in all_errors(code.n, w):
            if weight(err) == w and not decoder.succeeds(err):
                return w - 1, err
    return max_w, None


def exact_logical_rate(code, decoder, p, bias=None):
    """Exact logical failure probability under iid Pauli noise.

    bias = (px, py, pz) per-qubit probabilities; default depolarizing.
    Enumerates all 4^n errors, so n <= 10.
    """
    if bias is None:
        bias = (p / 3, p / 3, p / 3)
    px, py, pz = bias
    pI = 1 - px - py - pz
    fail = 0.0
    for err in all_errors(code.n):
        x, z = err
        nx = bin(x & ~z).count("1")
        ny = bin(x & z).count("1")
        nz = bin(z & ~x).count("1")
        prob = px ** nx * py ** ny * pz ** nz * pI ** (code.n - nx - ny - nz)
        if not decoder.succeeds(err):
            fail += prob
    return fail


def random_fault_failure(code, decoder, w, trials, rng):
    """Failure rate when w faults land on uniformly random sites/kinds."""
    fails = 0
    for _ in range(trials):
        sites = rng.sample(range(code.n), w)
        x = z = 0
        for i in sites:
            c = rng.choice("XYZ")
            if c in "XY":
                x |= 1 << i
            if c in "ZY":
                z |= 1 << i
        if not decoder.succeeds((x, z)):
            fails += 1
    return fails / trials


# ----------------------------------------------------------------------
# Faulty syndrome extraction, hook errors, gate propagation
# ----------------------------------------------------------------------

def min_faults_with_bad_syndrome(code, decoder, max_total=4):
    """Min total faults (data errors + flipped syndrome bits) to fail.

    The adversary may spend its budget corrupting the measurement record
    instead of the data; the decoder then 'corrects' a phantom error.
    """
    nbits = len(code.stabilizers)
    for total in range(max_total + 1):
        for dw in range(total + 1):
            sw = total - dw
            for err in all_errors(code.n, dw):
                if weight(err) != dw:
                    continue
                s_true = code.syndrome(err)
                for flips in itertools.combinations(range(nbits), sw):
                    s_obs = s_true
                    for b in flips:
                        s_obs ^= 1 << b
                    corr = decoder.correct(s_obs)
                    residual = mul(err, corr)
                    # one later ideal round cleans up a mere residual;
                    # failure means it survives that too
                    residual = mul(residual,
                                   decoder.correct(code.syndrome(residual)))
                    if code.logical_class(residual) != (0, 0):
                        return total, err, s_obs ^ s_true
    return None, None, None


def hook_error_weight(order, fault_position):
    """Z-stabilizer measurement: data controls, ancilla target.

    A Z fault on the ancilla partway through the CNOT sequence
    propagates Z onto every data qubit coupled afterwards.  Returns the
    data error mask produced by one ancilla fault after `fault_position`
    couplings, for the given coupling order.
    """
    mask = 0
    for q in order[fault_position:]:
        mask |= 1 << q
    return mask


def propagate_cnot(err_c, err_t):
    """Pauli propagation through CNOT (control, target), single qubits."""
    xc, zc = err_c
    xt, zt = err_t
    # X_c -> X_c X_t ; Z_t -> Z_c Z_t ; X_t, Z_c unchanged
    return (xc, zc ^ zt), (xt ^ xc, zt)


def propagate_toffoli(errs):
    """Pauli propagation through Toffoli (c1, c2, target), single qubits.

    X on a control spreads to a CZ-type correlated error, which is not
    Pauli; we return the Pauli part plus a flag for the non-Pauli part.
    Z on target spreads to Z on both controls (via CCZ symmetry).
    """
    (x1, z1), (x2, z2), (xt, zt) = errs
    non_pauli = bool(x1 or x2)
    return ((x1, z1 ^ zt), (x2, z2 ^ zt), (xt, zt)), non_pauli


def fanout_weight(n_targets):
    """One X fault on a control fanned out to n_targets CNOTs."""
    err_c, weight_t = (1, 0), 0
    for _ in range(n_targets):
        err_c, err_t = propagate_cnot(err_c, (0, 0))
        weight_t += weight(err_t)
    return weight(err_c) + weight_t


# ----------------------------------------------------------------------
# Repeated layers: correction cadence, adaptivity, concentration
# ----------------------------------------------------------------------

def layers_until_failure(code, decoder, faults_per_layer, correct_every,
                         adversary="targeted", rng=None, max_layers=200):
    """Simulate layers of adversarial faults with periodic correction.

    targeted: adversary adds faults completing a minimum-weight logical
    operator (knows the residual).  random: uniform sites/kinds.
    Returns the layer at which the logical state is lost, or None.
    """
    if rng is None:
        rng = random.Random(0)
    # a minimum-weight logical operator to aim at
    target = None
    for w in range(1, code.n + 1):
        for err in all_errors(code.n, w):
            if weight(err) == w and code.syndrome(err) == 0 \
                    and code.logical_class(err) != (0, 0):
                target = err
                break
        if target:
            break
    residual = (0, 0)
    for layer in range(1, max_layers + 1):
        for _ in range(faults_per_layer):
            if adversary == "targeted":
                # add one fault from the part of target not yet present
                need = mul(residual, target)
                sites = [i for i in range(code.n)
                         if (need[0] | need[1]) >> i & 1]
                if not sites:
                    sites = list(range(code.n))
                i = sites[0]
                kind = ("Y" if (need[0] >> i & 1) and (need[1] >> i & 1)
                        else "X" if (need[0] >> i & 1) else "Z")
                residual = mul(residual, pauli_at(code.n, i, kind))
            else:
                i = rng.randrange(code.n)
                residual = mul(residual,
                               pauli_at(code.n, i, rng.choice("XYZ")))
        if layer % correct_every == 0:
            corr = decoder.correct(code.syndrome(residual))
            residual = mul(residual, corr)
            if code.logical_class(residual) != (0, 0):
                return layer
            residual = (0, 0)  # stabilizer-equivalent to identity
    return None


def adaptive_game_value(code, decoder, budget_per_round, rounds):
    """Exact game: each round adversary adds <= budget faults (knowing
    the residual), then correction runs.  True iff adversary can force
    a logical failure within `rounds` rounds.  State = residual error
    canonicalised to (syndrome, logical class); after correction the
    syndrome is 0, so the only question is whether one round's budget
    can reach a failing pattern from a clean state -- unless the
    decoder leaves a non-stabilizer residual, which this checks exactly
    by exploring reachable residuals.
    """
    fault_options = all_errors(code.n, budget_per_round)
    reachable = {(0, 0)}
    for _ in range(rounds):
        nxt = set()
        for residual in reachable:
            for fault in fault_options:
                err = mul(residual, fault)
                corr = decoder.correct(code.syndrome(err))
                after = mul(err, corr)
                if code.logical_class(after) != (0, 0):
                    return True
                nxt.add(after)
        # canonicalise: residuals differing by stabilizer behave alike;
        # keep the set small by syndrome+class representatives
        canon = {}
        for r in nxt:
            canon.setdefault((code.syndrome(r), code.logical_class(r)), r)
        reachable = set(canon.values())
    return False


# ----------------------------------------------------------------------
# Coherent adversary (amplitudes kept)
# ----------------------------------------------------------------------

def coherent_failure_prob(code, decoder, amplitudes):
    """Exact logical failure probability of a coherent error unitary.

    amplitudes: dict Pauli error -> complex coefficient, sum |a|^2 = 1.
    Syndrome measurement projects onto syndrome sectors; within a
    sector, amplitudes with the same logical class interfere.  The
    decoder corrects by syndrome, so failure probability is the total
    weight of non-identity logical classes after projection.
    """
    sectors = defaultdict(complex)
    for err, amp in amplitudes.items():
        # class of err relative to the decoder's correction
        corr = decoder.correct(code.syndrome(err))
        cls = code.logical_class(mul(err, corr))
        sectors[(code.syndrome(err), cls)] += amp
    return sum(abs(a) ** 2 for (_, cls), a in sectors.items() if cls != (0, 0))


def rotation_error(code, sites, theta, axis="X"):
    """Product of exp(-i theta P_i / 2) over sites, as Pauli amplitudes."""
    amps = {(0, 0): 1.0 + 0j}
    for i in sites:
        p = pauli_at(code.n, i, axis)
        new = defaultdict(complex)
        for err, a in amps.items():
            new[err] += a * math.cos(theta / 2)
            new[mul(err, p)] += a * (-1j) * math.sin(theta / 2)
        amps = dict(new)
    return amps


def twirled_failure_prob(code, decoder, amplitudes):
    """Failure probability if the same error were Pauli-twirled first."""
    return sum(abs(a) ** 2 for err, a in amplitudes.items()
               if not decoder.succeeds(err))


# ----------------------------------------------------------------------
# Scaling families and the paper's overhead tradeoff
# ----------------------------------------------------------------------

def family_fraction(family, size):
    """(n, k, d, adversarial fraction (d-1)//2 / n) for code families."""
    if family == "repetition":
        n, k, d = size, 1, size
    elif family == "surface":
        d = size
        n, k = d * d, 1
    elif family == "concatenated-steane":
        level = size
        n, k, d = 7 ** level, 1, 3 ** level
    elif family == "good-qldpc":
        # hypothetical [[n, n/10, n/10]]: constant fraction
        n = size
        k, d = n // 10, n // 10
    elif family == "toric":
        L = size
        n, k, d = 2 * L * L, 2, L
    else:
        raise ValueError(family)
    budget = (d - 1) // 2
    return n, k, d, budget / n


def paper_tradeoff(eps, L, t, c_fault=1.0, a_fault=2.0, b_depth=2.0):
    """The theorem's shape with placeholder exponents (eps^{O(1)}):
    N = (1+eps)L physical qubits, fault budget c*eps^a*N per layer,
    depth eps^{-b}(L+t).  Returns (N, budget_per_layer, depth)."""
    N = (1 + eps) * L
    return N, c_fault * eps ** a_fault * N, eps ** (-b_depth) * (L + t)


def classical_adversarial_capacity(delta):
    """Adversarial (worst-case) capacity of the binary channel with
    error fraction delta is 1 - H(delta) for delta < 1/2 (list-decoding
    / capacity region); unique decoding needs rate < 1 - H(2 delta)."""
    def H(p):
        if p <= 0 or p >= 1:
            return 0.0
        return -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    return 1 - H(delta), (1 - H(2 * delta) if delta < 0.25 else 0.0)


def syndrome_ancilla_overhead(code, reuse=1):
    """Physical qubits if syndrome extraction uses `reuse` ancillas in
    parallel (1 = fully sequential reuse, len(stabilizers) = parallel):
    returns (total_qubits, extraction_rounds)."""
    rounds = math.ceil(len(code.stabilizers) / reuse)
    return code.n + reuse, rounds


def pauli_rotation_amplitudes(err, theta):
    """exp(-i theta P / 2) for a Pauli string P, as amplitudes."""
    return {(0, 0): math.cos(theta / 2) + 0j,
            err: -1j * math.sin(theta / 2)}
