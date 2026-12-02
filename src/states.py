import numpy as np

bra0 = np.array([[1, 0]], dtype="complex")
ket0 = bra0.conj().T
bra1 = np.array([[0, 1]], dtype="complex")
ket1 = bra1.conj().T

bra_plus = np.array([[1, 1]], dtype="complex")
bra_plus*=(0.5*np.sqrt(2))
ket_plus = bra_plus.conj().T

bra_minus = np.array([[1, -1]], dtype="complex")
bra_minus*=(0.5*np.sqrt(2))
ket_minus = bra_minus.conj().T

bra_plus_i = np.array([[1, -1j]], dtype="complex")
bra_plus_i*=(0.5*np.sqrt(2))
ket_plus_i = bra_plus_i.conj().T

bra_minus_i = np.array([[1, 1j]], dtype="complex")
bra_minus_i*=(0.5*np.sqrt(2))
ket_minus_i = bra_minus_i.conj().T

P0 = ket0 @ bra0
P1 = ket1 @ bra1