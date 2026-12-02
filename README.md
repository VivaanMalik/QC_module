# WEEK 1
## Learn to implement the basic gates in python (no python QC module to be used, only NumPy)
1. Create a n-qubit vector using direct product operation (kron)
2. Apply NOT gate on a single spin of n-qubits
3. Apply NOT gate on 2 qubits of n-spins
4. Apply CX gates

## Structure
### states.py
1. $|0 \rangle$
2. $|1 \rangle$
3. $|+ \rangle$
4. $|- \rangle$
5. $|+i \rangle$
6. $|-i \rangle$


### gates.py
1. $I$
2. $X$
3. $Y$
4. $Z$
5. $H$
6. $S$
7. $T$
8. $R_x(\theta)$
9. $R_y(\theta)$
10. $R_z(\theta)$
11. $\text{Phase}(\phi)$

### operators.py
1. single_gate(gate, n, target)
2. multi_gate(gate, n, targets)
3. controlled_gate(gate, n, control, target, control_state=1)

### circuit.py
#### Initialization and state management
1. \_\_init\_\_(self, state)
2. reset(self)

#### Internal operations
3. _apply_1_qubit_gate(self, gate, wires)

#### Single-qubit gates (wires accepts an integer or a list)
4. X(self, wires)
5. Y(self, wires)
6. Z(self, wires)
7. H(self, wires)
8. S(self, wires)
9. T(self, wires)
10. Rx(self, theta, wires)
11. Ry(self, theta, wires)
12. Rz(self, theta, wires)
13. Phase(self, phi, wires)

#### Controlled gates
14. CX(self, control, target)
15. CX_bar(self, control, target)
16. controlled(self, gate, control, target, control_state=1)

#### State information
17. state(self)
18. probabilities(self)
19. expectation(self, operator)
20. measure(self, shots=1)
21. dirac(self)
