import numpy as np
import scipy as sp
import scipy.sparse
import scipy.sparse.linalg

# =============================
# NUMPY SHORTCUTS
# =============================
INV = np.linalg.inv
DET = np.linalg.det
ABS = np.abs

# =============================
# GAUSS INTEGRATION
# =============================
def IntegrateOn2DDomainWithGaussN2(g):
    total = 0
    p = [-1/np.sqrt(3), 1/np.sqrt(3)]
    w = [1, 1]
    for i in range(2):
        for j in range(2):
            total += w[i] * w[j] * g(p[i], p[j])
    return total


def IntegrateOn2DBoundariesWithGaussN2(g):
    total = 0
    p = [-1/np.sqrt(3), 1/np.sqrt(3)]
    w = [1, 1]
    for i in range(2):
        rb = [p[i], p[i], -1, 1]
        sb = [-1, 1, p[i], p[i]]
        for k in range(4):
            total += w[i] * g(rb[k], sb[k], k)
    return total


# =============================
# SHAPE FUNCTIONS
# =============================
def SF(r, s):
    return 0.25 * np.asarray([
        (1 - r)*(1 - s),
        (1 + r)*(1 - s),
        (1 + r)*(1 + s),
        (1 - r)*(1 + s)
    ])


def dSF_dr(r, s):
    return 0.25 * np.asarray([
        [-1 + s, -1 + r],
        [ 1 - s, -1 - r],
        [ 1 + s,  1 + r],
        [-1 - s,  1 - r]
    ])


# =============================
# DATA STRUCTURES
# =============================
nodes = dict()
elements = dict()


class Node:
    def __init__(self, id, X, Y):
        self.id = id
        self.X = X
        self.Y = Y
        self.rest = [0, 0]
        self.force = [0, 0]
        self.disp = [0, 0]
        self.code = [-1, -1]
        self.values = []
        nodes[id] = self


def get_draw_value(node):
    return sum(node.values) / len(node.values)


class Element:
    def __init__(self, id, conn, E, p, h):
        self.id = id
        self.conn = [nodes[i] for i in conn]
        self.E = E
        self.p = p
        self.h = h

        self.boundaryForceX = [0]*4
        self.boundaryForceY = [0]*4
        self.volumeForce = [0, 0]

        elements[id] = self

    def code(self):
        return [n.code[0] for n in self.conn] + \
               [n.code[1] for n in self.conn]

    def XM(self):
        n1, n2, n3, n4 = self.conn
        return np.asarray([
            [n1.X, n2.X, n3.X, n4.X],
            [n1.Y, n2.Y, n3.Y, n4.Y]
        ])

    def JM(self, r, s):
        return self.XM() @ dSF_dr(r, s)

    def detJM(self, r, s):
        return ABS(DET(self.JM(r, s)))

    def dSF_dx(self, r, s):
        return dSF_dr(r, s) @ INV(self.JM(r, s))

    def BM(self, r, s):
        mat = self.dSF_dx(r, s)
        B = np.zeros((3, 8))

        B[0, 0:4] = mat[:, 0]
        B[1, 4:8] = mat[:, 1]
        B[2, 0:4] = mat[:, 1]
        B[2, 4:8] = mat[:, 0]

        return B

    def C(self):
        E = self.E
        p = self.p
        return E/(1 - p**2) * np.asarray([
            [1, p, 0],
            [p, 1, 0],
            [0, 0, 0.5*(1 - p)]
        ])

    def K(self):
        def dK(r, s):
            h = self.h
            C = self.C()
            B = self.BM(r, s)
            J = self.detJM(r, s)
            return h * B.T @ C @ B * J

        return IntegrateOn2DDomainWithGaussN2(dK)

    def Bvec(self):
        def dB(r, s):
            bx, by = self.volumeForce
            if bx == 0 and by == 0:
                return np.zeros(8)

            h = self.h
            J = self.detJM(r, s)
            SFV = SF(r, s)
            SF8 = np.concatenate((SFV, SFV))
            return h * J * SF8 * [bx, bx, bx, bx, by, by, by, by]

        return IntegrateOn2DDomainWithGaussN2(dB)

    def Svec(self):
        def dS(r, s, k):
            qx = self.boundaryForceX[k]
            qy = self.boundaryForceY[k]

            if qx == 0 and qy == 0:
                return np.zeros(8)

            SFV = SF(r, s)
            J = self.JM(r, s)
            JTJ = J.T @ J

            val = np.sqrt(JTJ[0, 0]) if k in [0,1] else np.sqrt(JTJ[1, 1])
            return val * np.concatenate((SFV*qx, SFV*qy))

        return IntegrateOn2DBoundariesWithGaussN2(dS)

    def setDisp(self, US):
        self.U = US[self.code()]

    def Sigma(self, r, s):
        return self.C() @ self.BM(r, s) @ self.U


# =============================
# MATERIAL
# =============================
E = 70e6
p = 0.33
h = 0.012

# =============================
# LOAD FILES
# =============================
with open("./meshes/nodes.txt", "r") as f:
    for line in f.readlines():
        ID, X, Y, Z = line.split(",")
        Node(int(ID), float(X), float(Y))

with open("./meshes/elements.txt", "r") as f:
    for line in f.readlines():
        ID, n1, n2, n3, n4 = line.split(",")
        Element(int(ID), [int(n1), int(n2), int(n3), int(n4)], E, p, h)


# =============================
# BOUNDARY CONDITIONS
# =============================
for id in [515, 102, 514, 513, 467, 468, 469, 87]:
    nodes[id].rest = [1, 1]

for id in range(165, 185):
    nodes[id].force = [0, -1]


# =============================
# DOF NUMBERING
# =============================
M = 0
for node in nodes.values():
    for i, rest in enumerate(node.rest):
        if rest == 0:
            node.code[i] = M
            M += 1

N = M

for node in nodes.values():
    for i, rest in enumerate(node.rest):
        if rest == 1:
            node.code[i] = M
            M += 1


# =============================
# GLOBAL SYSTEM
# =============================
US = np.zeros(M)
PS = np.zeros(M)
BS = np.zeros(M)
SS = np.zeros(M)

rows, cols, data = [], [], []

for elm in elements.values():
    code = elm.code()
    Ke = elm.K()

    rows += np.repeat(code, len(code)).tolist()
    cols += code * len(code)
    data += Ke.flatten().tolist()

KS = sp.sparse.coo_matrix((data, (rows, cols)), shape=(M, M)).tocsc()

for elm in elements.values():
    code = elm.code()
    BS[code] += elm.Bvec()
    SS[code] += elm.Svec()

for node in nodes.values():
    code = node.code
    US[code] = node.disp
    PS[code] = node.force


# =============================
# SOLVE
# =============================
K11 = KS[0:N, 0:N]
K12 = KS[0:N, N:M]
K21 = KS[N:M, 0:N]
K22 = KS[N:M, N:M]

U2 = US[N:M]
P1 = PS[0:N]
B1 = BS[0:N]
S1 = SS[0:N]

U1 = sp.sparse.linalg.bicg(K11, P1 + S1 + B1 - K12 @ U2)[0]

US = np.concatenate((U1, U2))

# =============================
# OUTPUT
# =============================
for id, node in nodes.items():
    ux, uy = US[node.code]
    print(f"Node {id}: ux={ux:.6f}, uy={uy:.6f}")