import numpy as np
from . import gates
from . import states

def repeated_kron(gate_seq):
    output = gate_seq[0]
    for i in gate_seq[1:]:
        output = np.kron(output, i)
    return output

def single_gate(gate, n, target):
    channel_gates = [gates.I]*n
    channel_gates[target]=gate
    return repeated_kron(channel_gates)

def multi_gate(gate, n, targets):
    channel_gates = [gates.I]*n
    for i in targets:
        channel_gates[i]=gate
    return repeated_kron(channel_gates)

def controlled_gate(gate, n, control, target, control_state=1):
    channel_gates = [gates.I]*n
    channel_gates_modified = [gates.I]*n
    channel_gates_modified[target]=gate
    channel_gates[control] = states.P0 if control_state==1 else states.P1
    channel_gates_modified[control] = states.P1 if control_state==1 else states.P0

    output1 = repeated_kron(channel_gates)
    output2 = repeated_kron(channel_gates_modified)
    return output1+output2
