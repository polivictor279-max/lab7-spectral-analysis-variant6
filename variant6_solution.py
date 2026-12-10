import numpy as np
import matplotlib.pyplot as plt

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

#Константи
VARIANT = 6
N = 256
T = 1.0
SIGMA = 0.15
RMSE_MAX = 0.40
M1 = 5
M2 = 20


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x


def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""

    #Створено нульовий комплексний масив X_trunc такої ж форми, як X
    X_trunc = np.zeros_like(X, dtype=np.complex128)

    #Перенесено постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]
    X_trunc[0] = X[0]
    if M > 0:
        X_trunc[1:M+1] = X[1:M+1]
        X_trunc[-M:] = X[-M:]

    #Виконано обернене перетворення і повернуто дійсну частину
    N = X.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(2j * np.pi * k * n / N)

    return (np.real(W @ X_trunc)) / N


def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і
    # x[1::2]
    pass


def main():
    #Масив часу
    t = np.linspace(0, T, N, endpoint=False)
    #Чистий базовий сигнал:
    s = 4.0 * (2 * (3 * t - np.floor(3 * t + 0.5)))
    #Шум
    rng = np.random.default_rng(seed=VARIANT)
    noise = rng.normal(0.0, SIGMA, N)
    #Згенеровані виміри
    x = s + noise
    #Збереження та перевірка вимірів сигналу
    np.savez("signal_data.npz", t=t, x=x)
    with np.load("signal_data.npz") as data: 
        t_loaded = data["t"]
        x_loaded = data["x"]

        print(
            f"'signal_data.npz'\n"
            f"  t: shape={t_loaded.shape}, dtype={t_loaded.dtype}, match={np.allclose(t, t_loaded)}\n"
            f"  x: shape={x_loaded.shape}, dtype={x_loaded.dtype}, match={np.allclose(x, x_loaded)}"
        )



if __name__ == "__main__": main()