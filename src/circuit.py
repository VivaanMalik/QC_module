import numpy as np
from . import gates
from . import operators

class QuantumCircuit:
    def __init__(self, bitstring:str):
        for i in bitstring:
            if i!="0" and i!="1":
                raise ValueError("Circuit can only be initialized to a bitstring")

        self.n = len(bitstring)
        self.dim = 2**self.n

        self._state = np.array([[0]*self.dim], dtype="complex")
        self._state[0, int(bitstring, 2)]=1
        self._state=self._state.T
        self._init_state = self._state.copy()

    def reset(self):
        self._state = self._init_state.copy()

    def _apply_1_qubit_gate(self, gate, wires):
        if isinstance(wires, int):
            # single gate
            self._state = operators.single_gate(gate, self.n, wires) @ self._state

        elif isinstance(wires, list) and all(
            isinstance(x, int) and not isinstance(x, bool) for x in wires
        ):
            # multi gate
            self._state = operators.multi_gate(gate, self.n, wires) @ self._state

        else:
            raise ValueError("Wires must be int or list of ints")

    def X(self, wires):
        self._apply_1_qubit_gate(gates.X, wires)

    def Y(self, wires):
        self._apply_1_qubit_gate(gates.Y, wires)

    def Z(self, wires):
        self._apply_1_qubit_gate(gates.Z, wires)

    def H(self, wires):
        self._apply_1_qubit_gate(gates.H, wires)

    def S(self, wires):
        self._apply_1_qubit_gate(gates.S, wires)

    def T(self, wires):
        self._apply_1_qubit_gate(gates.T, wires)

    def RX(self, theta, wires):
        gate = gates.RX(theta)
        self._apply_1_qubit_gate(gate, wires)

    def RY(self, theta, wires):
        gate = gates.RY(theta)
        self._apply_1_qubit_gate(gate, wires)

    def RZ(self, theta, wires):
        gate = gates.RZ(theta)
        self._apply_1_qubit_gate(gate, wires)

    def phase(self, phi, wires):
        gate = gates.phase(phi)
        self._apply_1_qubit_gate(gate, wires)

    def CX(self, control, target):
        self._state = operators.controlled_gate(gates.X, self.n, control, target) @ self._state

    def CX_bar(self, control, target):
        self._state = operators.controlled_gate(gates.X, self.n, control, target, 0) @ self._state

    def controlled(self, gate, control, target, control_state=1):
        self._state = operators.controlled_gate(gate, self.n, control, target, control_state) @ self._state

    def _get_dict(self):
        state = self._remove_global_phase()
        return {f"{i:0{self.n}b}":state[i] for i in range(self.dim)}

    def _remove_global_phase(self):
        idx = np.flatnonzero(np.abs(self._state) > 1e-5)[0]
        phase = np.angle(self._state[idx])

        return self._state * np.exp(-1j * phase)

    def state(self):
        return self._get_dict()

    def probabilities(self):
        dict = self._get_dict()
        for key in dict:
            dict[key] = np.real(dict[key]*np.conj(dict[key]))
        return dict

    def expectation(self, gate, target):
        return self._state.conj().T @ operators.single_gate(gate, self.n, target) @ self._state

    def measure(self, shots=1):
        probs = np.abs(self._state.ravel())**2
        probs/=probs.sum()

        outcomes = np.random.choice(
            self.dim,
            size=shots,
            p=probs
        )
        
        return [format(i, f"0{self.n}b") for i in outcomes]

    def dirac(self):

        out = ""
        for i in range(self.dim):
            amp = self._remove_global_phase()[i]
            if np.isclose(amp, 0):
                continue
            out+="" if np.isclose(amp, 1) else str(np.round(np.real_if_close(amp), 4))
            out+="|"
            out+=f"{i:0{self.n}b}"
            out+="⟩"
            out+=" + "
        if out.endswith(" + "):
            out = out[:-3]
        print(out)