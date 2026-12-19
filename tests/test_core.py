import math
import random
import unittest

from advfault_lab.core import *


class TestCodes(unittest.TestCase):
    def test_steane(self):
        c = steane_code(); c.check()
        self.assertEqual((c.n, c.k, c.distance()), (7, 1, 3))

    def test_shor(self):
        c = shor_code(); c.check()
        self.assertEqual((c.n, c.k, c.distance()), (9, 1, 3))

    def test_five_qubit(self):
        c = five_qubit_code(); c.check()
        self.assertEqual((c.n, c.k, c.distance()), (5, 1, 3))

    def test_repetition_distance_one_overall(self):
        # repetition code has quantum distance 1: a single Z is logical
        c = repetition_code(5); c.check()
        self.assertEqual(c.distance(), 1)
        self.assertEqual(c.syndrome(pauli_at(5, 0, "Z")), 0)
        self.assertNotEqual(c.logical_class(pauli_at(5, 0, "Z")), (0, 0))

    def test_toric(self):
        for L in (2, 3):
            c = toric_code(L); c.check()
            self.assertEqual((c.n, c.k), (2 * L * L, 2))
            self.assertEqual(c.distance(max_w=L), L)

    def test_stabilizer_membership(self):
        c = steane_code()
        for g in c.stabilizers:
            self.assertTrue(c.is_stabilizer(g))
        self.assertFalse(c.is_stabilizer(c.logical_x[0]))
        self.assertTrue(c.is_stabilizer((0, 0)))

    def test_same_syndrome_class_iff_stabilizer(self):
        c = five_qubit_code()
        rng = random.Random(1)
        errs = all_errors(5, 2)
        for _ in range(200):
            a, b = rng.choice(errs), rng.choice(errs)
            same = (c.syndrome(a) == c.syndrome(b)
                    and c.logical_class(a) == c.logical_class(b))
            self.assertEqual(same, c.is_stabilizer(mul(a, b)))


class TestAdversarialBudget(unittest.TestCase):
    def test_budget_is_floor_d_minus_1_over_2(self):
        for c in (steane_code(), shor_code(), five_qubit_code()):
            dec = MinWeightDecoder(c)
            budget, witness = adversarial_budget(c, dec)
            self.assertEqual(budget, 1)
            self.assertEqual(weight(witness), 2)
            self.assertFalse(dec.succeeds(witness))

    def test_all_weight_one_corrected(self):
        for c in (steane_code(), five_qubit_code()):
            dec = MinWeightDecoder(c)
            for err in all_errors(c.n, 1):
                self.assertTrue(dec.succeeds(err))

    def test_some_weight_two_survive(self):
        # adversary needs the *right* pair: not every weight-2 error fails
        c = steane_code(); dec = MinWeightDecoder(c)
        tot, fail = failing_counts(c, dec, 2)[2]
        self.assertGreater(fail, 0)
        self.assertLess(fail, tot)

    def test_repetition_budget_zero_despite_classical_strength(self):
        c = repetition_code(9); dec = MinWeightDecoder(c, max_w=4)
        budget, witness = adversarial_budget(c, dec, max_w=4)
        self.assertEqual(budget, 0)
        self.assertEqual(weight(witness), 1)  # one Z fault is logical

    def test_ml_decoder_beats_min_weight_under_depolarizing(self):
        c = steane_code()
        for p in (0.01, 0.05, 0.1):
            mw = exact_logical_rate(c, MinWeightDecoder(c), p)
            ml = exact_logical_rate(c, MLDecoder(c, p), p)
            self.assertLessEqual(ml, mw + 1e-15)

    def test_exact_rate_small_p_scaling(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        r1 = exact_logical_rate(c, dec, 0.01)
        r2 = exact_logical_rate(c, dec, 0.001)
        # leading term ~ p^2: ratio near 100
        self.assertTrue(50 < r1 / r2 < 200)

    def test_biased_noise_repetition(self):
        # repetition code is excellent against pure bit flips, helpless
        # against phase flips at the same rate
        c = repetition_code(7); dec = MinWeightDecoder(c, max_w=3)
        rx = exact_logical_rate(c, dec, 0, bias=(0.05, 0.0, 0.0))
        rz = exact_logical_rate(c, dec, 0, bias=(0.0, 0.0, 0.05))
        self.assertLess(rx, 0.001)
        self.assertGreater(rz, 0.25)


class TestSyndromeFaultsAndHooks(unittest.TestCase):
    def test_bad_syndrome_lowers_budget(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        total, err, flips = min_faults_with_bad_syndrome(c, dec)
        self.assertEqual(total, 2)  # 1 data + 1 flipped bit, or 2 flips...

    def test_hook_error_weight_depends_on_order(self):
        order = [0, 1, 2, 3]
        self.assertEqual(weight((hook_error_weight(order, 0), 0)), 4)
        self.assertEqual(weight((hook_error_weight(order, 3), 0)), 1)

    def test_cnot_propagation(self):
        c, t = propagate_cnot((1, 0), (0, 0))
        self.assertEqual((c, t), ((1, 0), (1, 0)))       # X spreads forward
        c, t = propagate_cnot((0, 0), (0, 1))
        self.assertEqual((c, t), ((0, 1), (0, 1)))       # Z spreads backward

    def test_fanout(self):
        self.assertEqual(fanout_weight(1), 2)
        self.assertEqual(fanout_weight(6), 7)  # one fault -> weight 7

    def test_toffoli_non_pauli_spread(self):
        out, non_pauli = propagate_toffoli(((1, 0), (0, 0), (0, 0)))
        self.assertTrue(non_pauli)
        out, non_pauli = propagate_toffoli(((0, 0), (0, 0), (0, 1)))
        self.assertFalse(non_pauli)
        self.assertEqual(out, ((0, 1), (0, 1), (0, 1)))


class TestLayersAndAdaptivity(unittest.TestCase):
    def test_correction_every_layer_holds_budget_one(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        self.assertFalse(adaptive_game_value(c, dec, 1, rounds=6))
        self.assertTrue(adaptive_game_value(c, dec, 2, rounds=1))

    def test_delayed_correction_lets_budget_accumulate(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        # 1 fault/layer, correct every layer: survives
        self.assertIsNone(layers_until_failure(c, dec, 1, 1, max_layers=50))
        # correct every 3 layers: adversary accumulates a logical
        layer = layers_until_failure(c, dec, 1, 3, max_layers=50)
        self.assertIsNotNone(layer)
        self.assertLessEqual(layer, 3)

    def test_random_faults_survive_longer_than_targeted(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        rng = random.Random(7)
        survivals = []
        for _ in range(30):
            layer = layers_until_failure(c, dec, 1, 3, adversary="random",
                                         rng=rng, max_layers=300)
            survivals.append(layer if layer else 300)
        self.assertGreater(sum(survivals) / len(survivals), 3)


class TestCoherentAdversary(unittest.TestCase):
    def test_single_qubit_rotation_fully_corrected(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        for theta in (0.1, 0.7, 1.5, math.pi):
            amps = rotation_error(c, [0], theta)
            self.assertAlmostEqual(coherent_failure_prob(c, dec, amps), 0.0,
                                   places=12)

    def test_coherent_vs_twirled(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        amps = rotation_error(c, [0, 1], 0.9)
        coh = coherent_failure_prob(c, dec, amps)
        tw = twirled_failure_prob(c, dec, amps)
        self.assertGreater(tw, 0)
        self.assertGreaterEqual(coh, 0.0)
        self.assertLessEqual(coh, 1.0)

    def test_amplitudes_normalised(self):
        c = steane_code()
        amps = rotation_error(c, [0, 1, 2], 0.5)
        self.assertAlmostEqual(sum(abs(a) ** 2 for a in amps.values()), 1.0)


class TestBicycleAndPauliRotation(unittest.TestCase):
    def test_bicycle_code(self):
        c = bicycle_code(8, (0, 2), (0, 1)); c.check()
        self.assertEqual((c.n, c.k, c.distance(max_w=4)), (16, 2, 3))

    def test_weight_two_pauli_rotation(self):
        c = steane_code(); dec = MinWeightDecoder(c)
        e = next(e for e in all_errors(7, 2)
                 if weight(e) == 2 and not dec.succeeds(e))
        for theta in (0.3, 0.9, 2.0):
            amps = pauli_rotation_amplitudes(e, theta)
            self.assertAlmostEqual(
                coherent_failure_prob(c, dec, amps),
                math.sin(theta / 2) ** 2, places=12)


class TestScaling(unittest.TestCase):
    def test_surface_fraction_vanishes(self):
        fracs = [family_fraction("surface", d)[3] for d in (3, 5, 11, 51)]
        self.assertTrue(all(a > b for a, b in zip(fracs, fracs[1:])))

    def test_good_qldpc_fraction_constant(self):
        f1 = family_fraction("good-qldpc", 1000)[3]
        f2 = family_fraction("good-qldpc", 100000)[3]
        self.assertAlmostEqual(f1, f2, places=2)
        self.assertGreater(f1, 0.04)

    def test_concatenated_fraction_decays(self):
        fracs = [family_fraction("concatenated-steane", l)[3]
                 for l in (1, 2, 3, 4)]
        self.assertTrue(all(a > b for a, b in zip(fracs, fracs[1:])))

    def test_paper_tradeoff_shape(self):
        N1, b1, d1 = paper_tradeoff(0.5, 1000, 100)
        N2, b2, d2 = paper_tradeoff(0.1, 1000, 100)
        self.assertLess(N2, N1)          # overhead -> 1
        self.assertLess(b2 / N2, b1 / N1)  # but fault fraction shrinks
        self.assertGreater(d2, d1)       # and depth grows

    def test_classical_capacity(self):
        cap, uniq = classical_adversarial_capacity(0.1)
        self.assertTrue(0.5 < cap < 0.55)
        self.assertLess(uniq, cap)

    def test_ancilla_overhead(self):
        c = steane_code()
        total_par, rounds_par = syndrome_ancilla_overhead(c, reuse=6)
        total_seq, rounds_seq = syndrome_ancilla_overhead(c, reuse=1)
        self.assertEqual((total_par, rounds_par), (13, 1))
        self.assertEqual((total_seq, rounds_seq), (8, 6))


if __name__ == "__main__":
    unittest.main()
