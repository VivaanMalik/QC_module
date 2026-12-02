import src as qp
import numpy as np

qc = qp.QuantumCircuit("00")
qc.H(0)
qc.dirac()

# Hadamard ZXZ decomposition
qc.RZ(np.pi/2, 0)
qc.RX(np.pi/2, 0)
qc.RZ(np.pi/2, 0)
qc.dirac()

# Hadamard decomposition RX(pi)RY(pi/2) = -iH
qc.RY(np.pi/2, 0)
qc.RX(np.pi, 0)
qc.dirac()

qc.CX(0, 1)
qc.dirac()

qc.X(0)
qc.dirac()
