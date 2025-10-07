import math

def f1(x, y):
    return x*x + x*y - 10

def f2(x, y):
    return y + 3*x*y*y - 57

def jacobian(x, y):
    return [
        [2*x + y, x],
        [3*y*y, 1 + 6*x*y]
    ]

def solve_linear_2x2(A, b):
    a, b1 = A[0][0], A[0][1]
    c, d = A[1][0], A[1][1]
    det = a*d - b1*c
    if abs(det) < 1e-15:
        raise ValueError("Determinant terlalu kecil (sistem hampir singular)")
    inv = [
        [ d/det, -b1/det ],
        [ -c/det, a/det ]
    ]
    return (inv[0][0]*b[0] + inv[0][1]*b[1],
            inv[1][0]*b[0] + inv[1][1]*b[1])

def newton_with_history(x0, y0, eps=1e-6, max_iter=100):
    x, y = x0, y0
    history = []
    for i in range(1, max_iter+1):
        F = [f1(x, y), f2(x, y)]
        J = jacobian(x, y)
        dx, dy = solve_linear_2x2(J, F)
        x_new = x - dx
        y_new = y - dy
        err = math.hypot(dx, dy)
        history.append(err)
        if err < eps:
            break
        x, y = x_new, y_new
    return x, y, history

def secant_method(x0, y0, x1, y1, eps=1e-6, max_iter=100):
    x_prev, y_prev = x0, y0
    x_cur, y_cur = x1, y1
    history = []
    for i in range(1, max_iter+1):
        Fp = [f1(x_prev, y_prev), f2(x_prev, y_prev)]
        Fc = [f1(x_cur, y_cur), f2(x_cur, y_cur)]
        dx = x_cur - x_prev
        dy = y_cur - y_prev
        dF1 = Fc[0] - Fp[0]
        dF2 = Fc[1] - Fp[1]
        if abs(dF1) < 1e-15 or abs(dF2) < 1e-15:
            break
        x_next = x_cur - Fc[0] * (dx / dF1)
        y_next = y_cur - Fc[1] * (dy / dF2)
        err = math.hypot(x_next - x_cur, y_next - y_cur)
        history.append(err)
        if err < eps:
            break
        x_prev, y_prev = x_cur, y_cur
        x_cur, y_cur = x_next, y_next
    return x_cur, y_cur, history

def iter_jacobi_with_history(x0, y0, eps, max_iter, g1, g2):
    x, y = x0, y0
    history = []
    for i in range(1, max_iter+1):
        x_new = g1(x, y)
        y_new = g2(x, y)
        err = math.hypot(x_new - x, y_new - y)
        history.append(err)
        if err < eps:
            break
        x, y = x_new, y_new
    return x, y, history

def iter_seidel_with_history(x0, y0, eps, max_iter, g1, g2):
    x, y = x0, y0
    history = []
    for i in range(1, max_iter+1):
        x_new = g1(x, y)
        y_new = g2(x_new, y)
        err = math.hypot(x_new - x, y_new - y)
        history.append(err)
        if err < eps:
            break
        x, y = x_new, y_new
    return x, y, history

# --- Fungsi g1, g2 ---
def g1A(x, y):
    val = 10 - x*y
    if val < 0:
        raise ValueError("Domain g1A: negative inside sqrt")
    return math.sqrt(val)

def g2A(x, y):
    return 57 - 3*x*y*y

def g1B(x, y):
    denom = y
    if abs(denom) < 1e-15:
        raise ValueError("Domain g1B: denom ≈ 0")
    return (10 - x*y) / denom

def g2B(x, y):
    val = 57 - y
    if val < 0:
        raise ValueError("Domain g2B: negative inside sqrt")
    denom = 3*x
    if abs(denom) < 1e-15:
        raise ValueError("Domain g2B: denom ≈ 0")
    return math.sqrt(val / denom)

# Fungsi bantu cetak riwayat dengan batas
def print_history(label, history, sol_x, sol_y, limit_print=10):
    print(f"--- {label} ---")
    n = len(history)
    # cetak hingga limit_print
    for i, err in enumerate(history[:limit_print], start=1):
        print(f"iter {i}: error = {err:.6e}")
    if n > limit_print:
        # cetak penanda dan iterasi terakhir
        print("  ...")
        print(f"iter {n}: error = {history[-1]:.6e}")
    print(f"Solusi: x = {sol_x:.8f}, y = {sol_y:.8f}\n")

if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6
    max_iter = 100

    # Newton
    xn, yn, hist_n = newton_with_history(x0, y0, eps, max_iter)
    print_history("Newton–Raphson", hist_n, xn, yn)

    # Secant
    xs, ys, hist_s = secant_method(x0, y0, x0 + 0.1, y0 + 0.1, eps, max_iter)
    print_history("Secant", hist_s, xs, ys)

    # Kombinasi fungsi g untuk IT
    combos = [
        ("g1A, g2A", g1A, g2A),
        ("g1A, g2B", g1A, g2B),
        ("g1B, g2A", g1B, g2A),
        ("g1B, g2B", g1B, g2B),
    ]
    for name, g1f, g2f in combos:
        # Jacobi
        try:
            xj, yj, hist_j = iter_jacobi_with_history(x0, y0, eps, max_iter, g1f, g2f)
            print_history(f"Jacobi ({name})", hist_j, xj, yj)
        except Exception as e:
            print(f"Jacobi ({name}): divergen / error → {e}\n")
        # Seidel
        try:
            xs2, ys2, hist_s2 = iter_seidel_with_history(x0, y0, eps, max_iter, g1f, g2f)
            print_history(f"Seidel ({name})", hist_s2, xs2, ys2)
        except Exception as e:
            print(f"Seidel ({name}): divergen / error → {e}\n")
