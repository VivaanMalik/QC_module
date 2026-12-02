import numpy as np

I = np.eye(2)

X = np.array([[0, 1],
              [1, 0]], dtype="complex")
Y = np.array([[0, -1j],
              [1j, 0]], dtype="complex")
Z = np.array([[1, 0],
              [0, -1]], dtype="complex")

H = np.array([[1, 1],
              [1, -1]], dtype="complex")
H*=(0.5*np.sqrt(2))

S = np.array([[1, 0],
              [0, 1j]], dtype="complex")
T = np.array([[1, 0],
              [0, (0.5*np.sqrt(2))*(1+1j)]], dtype="complex")

def RX(theta):
    x = theta/2
    c = np.cos(x)
    s = np.sin(x)
    return np.array([[c, -s*1j],
                     [-s*1j, c]], dtype="complex")

def RY(theta):
    x = theta/2
    c = np.cos(x)
    s = np.sin(x)
    return np.array([[c, -s],
                     [s, c]], dtype="complex")

def RZ(theta):
    x = theta/2
    c = np.cos(x)
    s = np.sin(x)
    return np.array([[c - 1j*s, 0],
                     [0, c + 1j*s]], dtype="complex")

def phase(phi):
    c = np.cos(phi)
    s = np.sin(phi)
    return np.array([[1, 0],
                     [0, c + 1j*s]], dtype="complex")