"""Benchmark tables for advfault-lab (exact enumeration, seeded)."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from advfault_lab.core import *


def table(title):
    print(f"\n== {title} ==")


def main():
    steane, shor, five = steane_code(), shor_code(), five_qubit_code()
    codes = [steane, shor, five, toric_code(3),
             bicycle_code(8, (0, 2), (0, 1), "bicycle [[16,2,3]]")]
    decs = {c.name: MinWeightDecoder(c, max_w=3) for c in codes}

    table("1. Codes: distance, adversarial budget, budget fraction")
    for c in codes:
        d = c.distance(max_w=4)
        budget, _ = adversarial_budget(c, decs[c.name], max_w=3)
        print(f"{c.name:16s} n={c.n:3d} k={c.k} d={d} budget={budget} "
              f"fraction={budget / c.n:.3f}")

    table("2. Failing errors by weight (min-weight decoder, exact)")
    for c in (steane, shor, five):
        dec = MinWeightDecoder(c)
        counts = failing_counts(c, dec, 4)
        row = "  ".join(f"w{w}:{f}/{t}={f/t:.3f}"
                        for w, (t, f) in counts.items() if w)
        print(f"{c.name:16s} {row}")

    table("3. Adversary vs random faults of the same weight (Steane)")
    dec = decs[steane.name]
    counts = failing_counts(steane, dec, 5)
    for w in range(1, 6):
        tot, fail = counts[w]
        print(f"w={w}: random failure={fail/tot:.4f}  "
              f"adversary failure={'1.0000' if fail else '0.0000'}")

    table("4. Exact logical rate, depolarizing: min-weight vs ML")
    for c in (steane, five):
        for p in (0.001, 0.01, 0.05, 0.1, 0.2):
            mw = exact_logical_rate(c, MinWeightDecoder(c), p)
            ml = exact_logical_rate(c, MLDecoder(c, p), p)
            print(f"{c.name:12s} p={p:<6} MW={mw:.3e} ML={ml:.3e} "
                  f"ratio={mw/ml if ml else float('inf'):.3f}")

    table("5. Biased noise: repetition vs Steane (exact)")
    rep = repetition_code(7)
    rep_dec = MinWeightDecoder(rep, max_w=3)
    for label, bias in [("X-only", (0.05, 0, 0)), ("Z-only", (0, 0, 0.05)),
                        ("Y-only", (0, 0.05, 0)), ("depol", (0.05/3,)*3)]:
        r = exact_logical_rate(rep, rep_dec, 0, bias=bias)
        s = exact_logical_rate(steane, MinWeightDecoder(steane), 0, bias=bias)
        print(f"{label:7s} p=0.05  repetition7={r:.3e}  Steane={s:.3e}")

    table("6. Repetition code: classical strength, quantum budget zero")
    for n in (3, 5, 7, 9, 15, 31):
        c = repetition_code(n)
        budget, witness = adversarial_budget(
            c, MinWeightDecoder(c, max_w=2), max_w=2)
        print(f"n={n:3d} X-fault budget={(n-1)//2} (fraction "
              f"{((n-1)//2)/n:.3f})  quantum budget={budget}")

    table("7. Faulty syndrome: min total faults (data + flipped bits)")
    for c in (steane, five, shor):
        total, err, flips = min_faults_with_bad_syndrome(
            c, MinWeightDecoder(c))
        print(f"{c.name:16s} min total={total}  data weight={weight(err)}"
              f"  flipped syndrome bits={bin(flips).count('1')}")

    table("8. Hook errors: one ancilla fault, coupling order matters")
    # Steane Z stabilizer on qubits {3,4,5,6}-style weight-4 support
    support = [i for i in range(7) if (steane.stabilizers[5][1] >> i) & 1]
    dec_full = MinWeightDecoder(steane)
    for pos in range(len(support) + 1):
        mask = hook_error_weight(support, pos)
        err = (0, mask)
        print(f"fault after {pos} couplings: data Z weight="
              f"{weight(err)} decoder "
              f"{'corrects' if dec_full.succeeds(err) else 'FAILS'}")

    table("9. Fault spread: fanout vs transversal")
    for m in (1, 2, 3, 6, 12):
        print(f"fanout to {m:2d} targets: one X fault -> weight "
              f"{fanout_weight(m)};  transversal: weight 1 per block")

    table("10. Correction cadence vs targeted adversary (Steane, 1/layer)")
    for every in (1, 2, 3, 4, 6):
        layer = layers_until_failure(steane, dec_full, 1, every,
                                     max_layers=100)
        rng = random.Random(3)
        rand = [layers_until_failure(steane, dec_full, 1, every,
                                     adversary="random", rng=rng,
                                     max_layers=300) or 300
                for _ in range(40)]
        print(f"correct every {every}: targeted kills at layer {layer}, "
              f"random mean survival {sum(rand)/len(rand):.1f}")

    table("11. Adaptive adversary game, correction every round (exact)")
    for budget in (1, 2):
        for rounds in (1, 3, 6):
            win = adaptive_game_value(steane, dec_full, budget, rounds)
            print(f"budget/round={budget} rounds={rounds}: "
                  f"adversary {'WINS' if win else 'cannot force failure'}")

    table("12. Coherent adversary: rotation errors, coherent vs twirled")
    for sites in ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3]):
        for theta in (0.3, 0.9, 1.8):
            amps = rotation_error(steane, sites, theta)
            coh = coherent_failure_prob(steane, dec_full, amps)
            tw = twirled_failure_prob(steane, dec_full, amps)
            print(f"sites={len(sites)} theta={theta}: coherent={coh:.4f} "
                  f"twirled={tw:.4f}")

    # a coherent rotation generated by one failing weight-2 Pauli string
    e_fail = next(e for e in all_errors(7, 2)
                  if weight(e) == 2 and not dec_full.succeeds(e))
    for theta in (0.3, 0.9, 1.8, 3.14159):
        amps = pauli_rotation_amplitudes(e_fail, theta)
        print(f"weight-2 Pauli rotation theta={theta}: coherent failure="
              f"{coherent_failure_prob(steane, dec_full, amps):.4f} "
              f"(sin^2(theta/2)={math.sin(theta/2)**2:.4f})")

    table("13. Degeneracy: syndrome sectors and coset sizes (Steane)")
    from collections import Counter
    sector_sizes = Counter()
    class_counts = {}
    for err in all_errors(7):
        sector_sizes[steane.syndrome(err)] += 1
        class_counts.setdefault(steane.syndrome(err), Counter())[
            steane.logical_class(err)] += 1
    print(f"syndromes={len(sector_sizes)} sector size="
          f"{set(sector_sizes.values())} classes per sector="
          f"{set(len(v) for v in class_counts.values())} "
          f"coset size={set(tuple(sorted(v.values())) for v in class_counts.values())}")

    table("14. Scaling: adversarial fraction by family")
    for family, sizes in [("repetition", (7, 31, 127)),
                          ("surface", (3, 7, 15, 31)),
                          ("toric", (3, 7, 15)),
                          ("concatenated-steane", (1, 2, 3)),
                          ("good-qldpc", (100, 1000, 10000))]:
        row = "  ".join(
            f"n={family_fraction(family, s)[0]}:"
            f"{family_fraction(family, s)[3]:.4f}" for s in sizes)
        print(f"{family:22s} {row}")

    table("15. Paper tradeoff shape + syndrome ancilla overhead")
    for eps in (0.5, 0.25, 0.1, 0.05, 0.01):
        N, budget, depth = paper_tradeoff(eps, L=1000, t=100)
        print(f"eps={eps:<5} N={N:7.1f} budget/layer={budget:8.2f} "
              f"({budget/N:.4f} of N) depth={depth:.3e}")
    for reuse in (1, 2, 3, 6):
        total, rounds = syndrome_ancilla_overhead(steane, reuse=reuse)
        print(f"Steane syndrome extraction, {reuse} ancilla(s): "
              f"total={total} qubits ({total/7:.2f}x), {rounds} round(s)")


if __name__ == "__main__":
    main()
