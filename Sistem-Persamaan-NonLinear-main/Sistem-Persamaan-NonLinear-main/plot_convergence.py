import matplotlib.pyplot as plt
from nonlinear_solvers import newton_with_history, iter_seidel_with_history, g1A, g2B

def plot_convergence(histories, labels):
    for hist, label in zip(histories, labels):
        plt.semilogy(range(1, len(hist) + 1), hist, marker='o', label=label)
    plt.xlabel("Iterasi (n)")
    plt.ylabel("Error ||Δ||")
    plt.title("Grafik Konvergensi: Error vs Iterasi")
    plt.legend()
    plt.grid(True, which="both", linestyle="--")
    plt.tight_layout()
    plt.show()

def main():
    x0, y0 = 1.5, 3.5
    eps = 1e-6
    max_iter = 100

    xn, yn, hist_n = newton_with_history(x0, y0, eps, max_iter)
    xs, ys, hist_s = iter_seidel_with_history(x0, y0, eps, max_iter, g1=g1A, g2=g2B)

    plot_convergence([hist_n, hist_s], ["Newton", "Seidel (g1A, g2B)"])

if __name__ == "__main__":
    main()
