"""Run from the project root with: python test.py

Tests the current src API using NumPy and Python's standard library only.
Wire 0 is the leftmost (most significant) qubit.
"""
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import src as qp

ATOL = 1e-8


def basis(bits):
    out = np.zeros(2 ** len(bits), dtype=complex)
    out[int(bits, 2)] = 1
    return out


def vector(qc):
    """Convert the current public state() dictionary to a flat vector."""
    state = qc.state()
    return np.array([state[format(i, f'0{qc.n}b')] for i in range(qc.dim)]).reshape(-1)


class ArrayTests(unittest.TestCase):
    def assertArray(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0)

    def assertState(self, qc, expected):
        # Global phase is physically irrelevant for an isolated state.
        actual = vector(qc)
        expected = np.asarray(expected, dtype=complex).reshape(-1)
        overlap = np.vdot(expected, actual)
        if abs(overlap) > ATOL:
            actual = actual * np.exp(-1j * np.angle(overlap))
        self.assertArray(actual, expected)


class TestStates(ArrayTests):
    def test_real_basis_states(self):
        for name, expected in [('0', [1, 0]), ('1', [0, 1]),
                               ('_plus', np.array([1, 1])/np.sqrt(2)),
                               ('_minus', np.array([1, -1])/np.sqrt(2))]:
            with self.subTest(state=name):
                ket = getattr(qp.states, 'ket'+name)
                bra = getattr(qp.states, 'bra'+name)
                self.assertArray(ket, np.array(expected).reshape(2, 1))
                self.assertArray(bra, ket.conj().T)

    def test_complex_basis_states(self):
        for name, sign in [('_plus_i', 1), ('_minus_i', -1)]:
            with self.subTest(state=name):
                ket = np.array([[1], [sign*1j]])/np.sqrt(2)
                self.assertArray(getattr(qp.states, 'ket'+name), ket)

    def test_complex_bras(self):
        for name, sign in [('_plus_i', 1), ('_minus_i', -1)]:
            with self.subTest(state=name):
                self.assertArray(getattr(qp.states, 'bra'+name),
                                 np.array([[1, -sign*1j]])/np.sqrt(2))

    def test_projectors(self):
        p0, p1 = qp.states.P0, qp.states.P1
        self.assertArray(p0, [[1, 0], [0, 0]])
        self.assertArray(p1, [[0, 0], [0, 1]])
        self.assertArray(p0+p1, np.eye(2))
        self.assertArray(p0 @ p1, np.zeros((2, 2)))

    def test_n_qubit_kron(self):
        result = qp.operators.repeated_kron([qp.states.ket1, qp.states.ket0,
                                              qp.states.ket_plus])
        self.assertArray(result.ravel(), (basis('100')+basis('101'))/np.sqrt(2))


class TestGates(ArrayTests):
    def test_gate_matrices(self):
        expected = {'I': [[1, 0], [0, 1]], 'X': [[0, 1], [1, 0]],
                    'Y': [[0, -1j], [1j, 0]], 'Z': [[1, 0], [0, -1]],
                    'H': np.array([[1, 1], [1, -1]])/np.sqrt(2),
                    'S': [[1, 0], [0, 1j]], 'T': [[1, 0], [0, np.exp(1j*np.pi/4)]]}
        for name, matrix in expected.items():
            with self.subTest(gate=name):
                self.assertArray(getattr(qp.gates, name), matrix)

    def test_rotation_matrices(self):
        for t in [0, 0.37, np.pi/2, np.pi, -0.8]:
            c, s = np.cos(t/2), np.sin(t/2)
            with self.subTest(theta=t):
                self.assertArray(qp.gates.RX(t), [[c, -1j*s], [-1j*s, c]])
                self.assertArray(qp.gates.RY(t), [[c, -s], [s, c]])
                self.assertArray(qp.gates.RZ(t), np.diag([np.exp(-1j*t/2), np.exp(1j*t/2)]))
                self.assertArray(qp.gates.phase(t), np.diag([1, np.exp(1j*t)]))

    def test_unitarity(self):
        matrices = [getattr(qp.gates, name) for name in ['I','X','Y','Z','H','S','T']]
        matrices += [f(0.73) for f in [qp.gates.RX, qp.gates.RY, qp.gates.RZ, qp.gates.phase]]
        for u in matrices:
            self.assertArray(u.conj().T @ u, np.eye(2))


class TestOperators(ArrayTests):
    def test_single_gate(self):
        x = np.array([[0, 1], [1, 0]])
        for wire in range(3):
            factors = [np.eye(2) for _ in range(3)]
            factors[wire] = x
            self.assertArray(qp.operators.single_gate(qp.gates.X, 3, wire),
                             np.kron(np.kron(factors[0], factors[1]), factors[2]))

    def test_multi_gate(self):
        expected = np.kron(np.kron(qp.gates.X, np.eye(2)), qp.gates.X)
        self.assertArray(qp.operators.multi_gate(qp.gates.X, 3, [0, 2]), expected)

    def test_controlled_gate_truth_tables(self):
        # Exhaustive positive/negative controls, every wire pair, every basis input.
        n = 3
        for control in range(n):
            for target in range(n):
                if control == target:
                    continue
                for condition in [0, 1]:
                    with self.subTest(control=control, target=target, condition=condition):
                        u = qp.operators.controlled_gate(qp.gates.X, n, control, target, condition)
                        expected = np.zeros((2**n, 2**n))
                        for col in range(2**n):
                            bits = list(format(col, f'0{n}b'))
                            if int(bits[control]) == condition:
                                bits[target] = str(1-int(bits[target]))
                            expected[int(''.join(bits), 2), col] = 1
                        self.assertArray(u, expected)
                        self.assertArray(u.conj().T @ u, np.eye(2**n))


class TestCircuit(ArrayTests):
    def test_initialization(self):
        for bits in ['0', '1', '010', '1011']:
            with self.subTest(bits=bits):
                qc = qp.QuantumCircuit(bits)
                self.assertEqual(qc.n, len(bits))
                self.assertEqual(qc.dim, 2**len(bits))
                self.assertState(qc, basis(bits))

    def test_invalid_bitstring(self):
        with self.assertRaises(ValueError):
            qp.QuantumCircuit('012')

    def test_reset(self):
        qc = qp.QuantumCircuit('101')
        qc.H(0)
        qc.X([1, 2])
        qc.reset()
        self.assertState(qc, basis('101'))

    def test_single_not(self):
        qc = qp.QuantumCircuit('01001')
        qc.X(1)
        self.assertState(qc, basis('00001'))

    def test_multiple_not(self):
        qc = qp.QuantumCircuit('01001')
        qc.X([1, 3])
        self.assertState(qc, basis('00011'))

    def test_hadamard(self):
        qc = qp.QuantumCircuit('0')
        qc.H(0)
        self.assertState(qc, [1/np.sqrt(2), 1/np.sqrt(2)])
        qc.H(0)
        self.assertState(qc, [1, 0])

    def test_other_single_gates(self):
        for name, phase in [('Z', -1), ('S', 1j), ('T', np.exp(1j*np.pi/4))]:
            with self.subTest(gate=name):
                qc = qp.QuantumCircuit('0')
                qc.H(0)
                getattr(qc, name)(0)
                self.assertState(qc, np.array([1, phase])/np.sqrt(2))
        qc = qp.QuantumCircuit('0')
        qc.H(0)
        qc.Y(0)
        self.assertState(qc, np.array([-1j, 1j])/np.sqrt(2))

    def test_rotations_and_phase(self):
        for name, expected in [('RX', np.array([1, -1j])/np.sqrt(2)),
                               ('RY', np.array([1, 1])/np.sqrt(2))]:
            qc = qp.QuantumCircuit('0')
            getattr(qc, name)(np.pi/2, 0)
            self.assertState(qc, expected)
        for name in ['RZ', 'phase']:
            qc = qp.QuantumCircuit('0')
            qc.H(0)
            getattr(qc, name)(np.pi/2, 0)
            self.assertState(qc, np.array([1, 1j])/np.sqrt(2))

    def test_cx(self):
        qc = qp.QuantumCircuit('100')
        qc.CX(0, 2)
        self.assertState(qc, basis('101'))
        qc.CX(0, 2)
        self.assertState(qc, basis('100'))

    def test_cx_bar(self):
        qc = qp.QuantumCircuit('001')
        qc.CX_bar(0, 2)
        self.assertState(qc, basis('000'))
        qc = qp.QuantumCircuit('101')
        qc.CX_bar(0, 2)
        self.assertState(qc, basis('101'))

    def test_generic_controlled(self):
        qc = qp.QuantumCircuit('001')
        qc.controlled(qp.gates.H, 2, 0)
        self.assertState(qc, (basis('001')+basis('101'))/np.sqrt(2))
        qc = qp.QuantumCircuit('000')
        qc.controlled(qp.gates.H, 2, 0, control_state=0)
        self.assertState(qc, (basis('000')+basis('100'))/np.sqrt(2))

    def test_bell_state_and_probabilities(self):
        qc = qp.QuantumCircuit('00')
        qc.H(0)
        qc.CX(0, 1)
        self.assertState(qc, (basis('00')+basis('11'))/np.sqrt(2))
        probs = qc.probabilities()
        self.assertArray([np.asarray(probs[k]).item() for k in ['00','01','10','11']],
                         [0.5, 0, 0, 0.5])

    def test_normalization(self):
        qc = qp.QuantumCircuit('000')
        qc.H([0, 2])
        qc.RX(0.42, 1)
        qc.CX(2, 0)
        qc.T(2)
        self.assertAlmostEqual(float(np.linalg.norm(vector(qc))), 1.0)

    def test_expectation_real_state(self):
        qc = qp.QuantumCircuit('0')
        self.assertArray(np.asarray(qc.expectation(qp.gates.Z, 0)).item(), 1)
        qc.H(0)
        self.assertArray(np.asarray(qc.expectation(qp.gates.X, 0)).item(), 1)

    def test_expectation_complex_state(self):
        qc = qp.QuantumCircuit('0')
        qc.H(0)
        qc.S(0)  # |+i>, eigenstate of Y with eigenvalue +1
        self.assertArray(np.asarray(qc.expectation(qp.gates.Y, 0)).item(), 1)

    def test_measure_deterministic(self):
        qc = qp.QuantumCircuit('101')
        self.assertEqual(qc.measure(10), ['101']*10)

    def test_measure_bell(self):
        qc = qp.QuantumCircuit('00')
        qc.H(0)
        qc.CX(0, 1)
        old = vector(qc).copy()
        rng_state = np.random.get_state()
        try:
            np.random.seed(42)
            samples = qc.measure(2000)
        finally:
            np.random.set_state(rng_state)
        self.assertEqual(len(samples), 2000)
        self.assertTrue(set(samples) <= {'00', '11'})
        self.assertLess(abs(samples.count('00')/2000 - 0.5), 0.06)
        self.assertArray(vector(qc), old)  # terminal sampling is non-destructive

    def test_remove_global_phase_helper(self):
        qc = qp.QuantumCircuit('0')
        qc.Y(0)  # i|1>
        qc._remove_global_phase()
        self.assertArray(qc._state.ravel(), basis('1'))

    def test_state_removes_global_phase(self):
        # state() currently calls the helper, so test that the result uses it.
        qc = qp.QuantumCircuit('0')
        qc.Y(0)
        self.assertArray(vector(qc), basis('1'))

    def test_dirac(self):
        qc = qp.QuantumCircuit('01')
        buf = io.StringIO()
        with redirect_stdout(buf):
            qc.dirac()
        self.assertEqual(buf.getvalue().strip(), '|01⟩')


if __name__ == '__main__':
    unittest.main(verbosity=2)
