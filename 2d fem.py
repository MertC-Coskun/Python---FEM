import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1) PROBLEM VERILERI (SI birimleri)
# ============================================================

E = 70e9                 # Pa
nu = 0.33
thickness = 0.012        # m   (h = 1.2 cm)
rho = 2700.0             # kg/m^3  (2.7 g/cm^3)
g = 9.81                 # m/s^2

Lx = 0.80                # m   (80 cm)
Ly = 0.24                # m   (24 cm)

P_right = 200e3          # N   (200 kN)
q_top = -100e3           # N/m (asagi yonlu, bu yüzden eksi)

# Sol kenardaki zorlanmis yer degistirme:
# u_x = 0.005 * y
# u_y = 0
def prescribed_left_edge_displacement(x, y):
    ux = 0.005 * y
    uy = 0.0
    return ux, uy

# Ust kenardaki yayili yukun uygulandigi aralik
# Not: Sekilden tam aralik net olmadigi icin yaklasik bir secim yaptim.
# Dilersen bunlari degistirebilirsin.
q_x_start = 0.40 * Lx
q_x_end   = 0.70 * Lx

# Mesh boyutu (sekle benzer ince bir mesh)
nx = 8   # x yonunde eleman sayisi
ny = 3   # y yonunde eleman sayisi

# ============================================================
# 2) MALZEME MATRISI (Plane Stress)
# ============================================================

D = (E / (1.0 - nu**2)) * np.array([
    [1.0, nu, 0.0],
    [nu, 1.0, 0.0],
    [0.0, 0.0, (1.0 - nu) / 2.0]
])

# ============================================================
# 3) MESH OLUSTURMA
# ============================================================

dx = Lx / nx
dy = Ly / ny

nodes = []
for j in range(ny + 1):
    y = j * dy
    for i in range(nx + 1):
        x = i * dx
        nodes.append([x, y])

nodes = np.array(nodes)
n_nodes = len(nodes)
n_dofs = 2 * n_nodes

# Q4 eleman baglantilari
# Dugum sirasi:
# n1 ---- n2
# |       |
# n4 ---- n3
#
# ama burada klasik CCW:
# n1 = sol-alt, n2 = sag-alt, n3 = sag-ust, n4 = sol-ust
elements = []
for j in range(ny):
    for i in range(nx):
        n1 = j * (nx + 1) + i
        n2 = n1 + 1
        n4 = n1 + (nx + 1)
        n3 = n4 + 1
        elements.append([n1, n2, n3, n4])

elements = np.array(elements, dtype=int)

# ============================================================
# 4) SEKIL FONKSIYONLARI VE YARDIMCI FONKSIYONLAR
# ============================================================

def shape_functions_Q4(xi, eta):
    N = 0.25 * np.array([
        (1 - xi) * (1 - eta),   # N1
        (1 + xi) * (1 - eta),   # N2
        (1 + xi) * (1 + eta),   # N3
        (1 - xi) * (1 + eta)    # N4
    ])
    return N

def dN_dxi_Q4(xi, eta):
    dN_dxi = 0.25 * np.array([
        -(1 - eta),
         (1 - eta),
         (1 + eta),
        -(1 + eta)
    ])
    dN_deta = 0.25 * np.array([
        -(1 - xi),
        -(1 + xi),
         (1 + xi),
         (1 - xi)
    ])
    return dN_dxi, dN_deta

def B_matrix_Q4(xi, eta, coords):
    """
    coords: (4x2) eleman dugum koordinatlari
    """
    dN_dxi, dN_deta = dN_dxi_Q4(xi, eta)

    J = np.zeros((2, 2))
    for a in range(4):
        J[0, 0] += dN_dxi[a]  * coords[a, 0]
        J[0, 1] += dN_deta[a] * coords[a, 0]
        J[1, 0] += dN_dxi[a]  * coords[a, 1]
        J[1, 1] += dN_deta[a] * coords[a, 1]

    detJ = np.linalg.det(J)
    invJ = np.linalg.inv(J)

    dN_dx = np.zeros(4)
    dN_dy = np.zeros(4)

    for a in range(4):
        grad_nat = np.array([dN_dxi[a], dN_deta[a]])
        grad_xy = invJ @ grad_nat
        dN_dx[a] = grad_xy[0]
        dN_dy[a] = grad_xy[1]

    B = np.zeros((3, 8))
    for a in range(4):
        B[0, 2*a]     = dN_dx[a]
        B[1, 2*a + 1] = dN_dy[a]
        B[2, 2*a]     = dN_dy[a]
        B[2, 2*a + 1] = dN_dx[a]

    return B, detJ, J

def element_stiffness_Q4(coords, D, thickness):
    # 2x2 Gauss
    gp = 1.0 / np.sqrt(3.0)
    gauss_points = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

    ke = np.zeros((8, 8))

    for xi, eta in gauss_points:
        B, detJ, _ = B_matrix_Q4(xi, eta, coords)
        ke += B.T @ D @ B * detJ * thickness

    return ke

def element_body_force_Q4(coords, thickness, bx, by):
    """
    Hacim kuvveti: b = [bx, by] N/m^3
    """
    gp = 1.0 / np.sqrt(3.0)
    gauss_points = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

    fe = np.zeros(8)

    for xi, eta in gauss_points:
        N = shape_functions_Q4(xi, eta)
        _, detJ, _ = B_matrix_Q4(xi, eta, coords)

        Nmat = np.zeros((2, 8))
        for a in range(4):
            Nmat[0, 2*a]     = N[a]
            Nmat[1, 2*a + 1] = N[a]

        bvec = np.array([bx, by])  # N/m^3
        fe += Nmat.T @ bvec * detJ * thickness

    return fe

def edge_traction_Q4(coords_edge, thickness, tx, ty):
    """
    2 dugumlu bir kenar icin esit dagilmis cekme/yuk.
    coords_edge: (2x2)
    traction = [tx, ty] N/m^2 degil burada sekilde verilen q = N/m
    Ama 2D plane stress'te kenar yuku genelde N/m (uzunluk basina kuvvet) olarak kullanilir.
    Esdeger nodal kuvvet:
        fe_edge = integral(N^T * t * thickness?) 
    Burada sekilde 100 kN/m ifadesini dogrudan 2D kenar yuku olarak yorumlayip
    thickness ile tekrar carpmiyoruz.
    """
    x1, y1 = coords_edge[0]
    x2, y2 = coords_edge[1]
    L = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    # 2 nodlu kenarda uniform yuk icin
    # [Fx1, Fy1, Fx2, Fy2] = L/2 * [tx, ty, tx, ty]
    return (L / 2.0) * np.array([tx, ty, tx, ty])

def dof_map_for_element(conn):
    dofs = []
    for n in conn:
        dofs.extend([2*n, 2*n + 1])
    return dofs

# ============================================================
# 5) GLOBAL K VE F
# ============================================================

K = np.zeros((n_dofs, n_dofs))
F = np.zeros(n_dofs)

# Hacim kuvveti (agirlik)
# N/m^3
bx = 0.0
by = -rho * g

# Elemanlar uzerinden assemble
for e, conn in enumerate(elements):
    coords = nodes[conn, :]
    ke = element_stiffness_Q4(coords, D, thickness)
    fe_body = element_body_force_Q4(coords, thickness, bx, by)

    edofs = dof_map_for_element(conn)

    for a in range(8):
        F[edofs[a]] += fe_body[a]
        for b_ in range(8):
            K[edofs[a], edofs[b_]] += ke[a, b_]

# ============================================================
# 6) UST KENAR YAYILI YUKU EKLE
# ============================================================

tol = 1e-12

for i in range(nx):
    nA = ny * (nx + 1) + i
    nB = nA + 1

    xA, yA = nodes[nA]
    xB, yB = nodes[nB]

    # Ust kenarda olduklarini kontrol et
    if abs(yA - Ly) < tol and abs(yB - Ly) < tol:
        x_mid = 0.5 * (xA + xB)
        if q_x_start <= x_mid <= q_x_end:
            fe_edge = edge_traction_Q4(
                np.array([[xA, yA], [xB, yB]]),
                thickness,
                tx=0.0,
                ty=q_top
            )
            edge_dofs = [2*nA, 2*nA + 1, 2*nB, 2*nB + 1]
            F[edge_dofs] += fe_edge

# ============================================================
# 7) SAG ORTAYA NOKTASAL YUK EKLE
# ============================================================

# Sag kenardaki orta dugume en yakin dugumu buluyoruz
right_nodes = [i for i, (x, y) in enumerate(nodes) if abs(x - Lx) < tol]
right_nodes = sorted(right_nodes, key=lambda n: abs(nodes[n, 1] - Ly/2))
mid_right_node = right_nodes[0]

F[2*mid_right_node] += P_right  # +x yonunde 200 kN

# ============================================================
# 8) DIRICHLET SINIR KOSULU: SOL KENAR
#    u_x = 0.005 y, u_y = 0
# ============================================================

prescribed_dofs = []
prescribed_vals = []

for n, (x, y) in enumerate(nodes):
    if abs(x - 0.0) < tol:
        ux, uy = prescribed_left_edge_displacement(x, y)
        prescribed_dofs.extend([2*n, 2*n + 1])
        prescribed_vals.extend([ux, uy])

prescribed_dofs = np.array(prescribed_dofs, dtype=int)
prescribed_vals = np.array(prescribed_vals, dtype=float)

all_dofs = np.arange(n_dofs)
free_dofs = np.setdiff1d(all_dofs, prescribed_dofs)

# Sistem bolme
K_ff = K[np.ix_(free_dofs, free_dofs)]
K_fp = K[np.ix_(free_dofs, prescribed_dofs)]
F_f = F[free_dofs]

u_prescribed = prescribed_vals

# K_ff * u_f = F_f - K_fp * u_p
rhs = F_f - K_fp @ u_prescribed
u_free = np.linalg.solve(K_ff, rhs)

# Tum yer degistirme vektoru
U = np.zeros(n_dofs)
U[free_dofs] = u_free
U[prescribed_dofs] = u_prescribed

# Reaksiyonlar
R = K @ U - F

# ============================================================
# 9) SONUCLAR
# ============================================================

Ux = U[0::2]
Uy = U[1::2]
Umag = np.sqrt(Ux**2 + Uy**2)

print("\n===== COZUM OZETI =====")
print(f"Toplam node sayisi   : {n_nodes}")
print(f"Toplam eleman sayisi : {len(elements)}")
print(f"Toplam DOF           : {n_dofs}")
print(f"Sag-orta dugum       : {mid_right_node}")
print(f"Maks |Ux|            : {np.max(np.abs(Ux)):.6e} m")
print(f"Maks |Uy|            : {np.max(np.abs(Uy)):.6e} m")
print(f"Maks |U|             : {np.max(Umag):.6e} m")

print("\nSol kenar reaksiyonlarinin toplami:")
Rx = np.sum(R[prescribed_dofs[0::2]])
Ry = np.sum(R[prescribed_dofs[1::2]])
print(f"Toplam Rx = {Rx:.6e} N")
print(f"Toplam Ry = {Ry:.6e} N")

# ============================================================
# 10) ELEMAN GERILMELERI (Merkezde)
# ============================================================

def element_center_stress(coords, ue, D):
    xi = 0.0
    eta = 0.0
    B, detJ, _ = B_matrix_Q4(xi, eta, coords)
    strain = B @ ue
    stress = D @ strain
    return strain, stress

elem_sigmas = []
for conn in elements:
    coords = nodes[conn, :]
    edofs = dof_map_for_element(conn)
    ue = U[edofs]
    eps, sig = element_center_stress(coords, ue, D)
    elem_sigmas.append(sig)

elem_sigmas = np.array(elem_sigmas)

print("\nIlk 5 eleman merkez gerilmesi [sig_x, sig_y, tau_xy] (Pa):")
for i in range(min(5, len(elem_sigmas))):
    print(f"Eleman {i}: {elem_sigmas[i]}")

# ============================================================
# 11) GORSELLESTIRME
# ============================================================

scale = 200  # gorunur olsun diye abartili cizim

deformed_nodes = nodes.copy()
deformed_nodes[:, 0] += scale * Ux
deformed_nodes[:, 1] += scale * Uy

plt.figure(figsize=(12, 4))

# Orijinal mesh
for conn in elements:
    poly = np.vstack([nodes[conn], nodes[conn[0]]])
    plt.plot(poly[:, 0], poly[:, 1], 'k--', linewidth=0.8, alpha=0.5)

# Deforme mesh
for conn in elements:
    poly = np.vstack([deformed_nodes[conn], deformed_nodes[conn[0]]])
    plt.plot(poly[:, 0], poly[:, 1], 'b-', linewidth=1.5)

plt.axis('equal')
plt.title(f"Orijinal (kesikli) ve deforme sekil (mavi), olcek = {scale}")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.grid(True)
plt.show()

# Dugumlerde deplasman buyuklugu
plt.figure(figsize=(12, 4))
sc = plt.scatter(nodes[:, 0], nodes[:, 1], c=Umag, s=60)
plt.colorbar(sc, label="|U| [m]")
plt.title("Dugumlerde deplasman buyuklugu")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.axis('equal')
plt.grid(True)
plt.show()
