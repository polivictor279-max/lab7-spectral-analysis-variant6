import numpy as np
import matplotlib.pyplot as plt
import timeit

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


def idft_approx(X: np.ndarray, M: int | np.integer) -> np.ndarray:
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

    #Перевірка розміру вхідного масиву
    N = x.size
    if (N & (N-1) != 0) or N == 0:
        raise ValueError("Довжина масиву має бути степенем двійки!")

    #Реалізувано базовий випадок та рекурсивне розбиття на парні і непарні елементи
    if N <= 1:
        return x.astype(np.complex128)
    
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N)

    #Об'єднуємо результат з поправкою на "зсув"
    return np.concatenate([even + factor * odd, even - factor * odd])


def calc_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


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

    #Порівняння різних алгоритмів перетворення Фур'є
    X_dft = dft_matrix(x_loaded)
    X_fft = fft_recursive(x_loaded)
    X_ref = np.fft.fft(x_loaded)
    max_err_dft = np.max(np.abs(X_dft - X_ref))
    max_err_fft = np.max(np.abs(X_fft - X_ref))
    print(
        f"Fourier Transform referenсe match:\n"
        f"  dft_matrix: {np.allclose(X_dft, X_ref)}\n"
        f"  dft_matrix max error: {max_err_dft:.2e}\n"
        f"  fft_recursive: {np.allclose(X_fft, X_ref)}\n"
        f"  fft_recursive max error: {max_err_fft:.2e}"
    )
    N_bench = 1024
    runs = 10
    x_bench = rng.normal(0.0, 1.0, N_bench)
    t_dft = timeit.timeit(lambda: dft_matrix(x_bench), number=runs) / runs * 1000
    t_fft = timeit.timeit(lambda: fft_recursive(x_bench), number=runs) / runs * 1000
    speedup = t_dft / t_fft
    print(
        f"Speed benchmark:\n"
        f"  dft_matrix exec time: {t_dft:.2f} ms\n"
        f"  fft_recursive exec time: {t_fft:.2f} ms\n"
        f"    speedup: {speedup:.1f}x"
    )

    #Дослідження похибки апроксимації від кількості гармонік (для FFT)
    M_values = np.arange(1, N // 2 + 1)
    rmse_values = np.array([calc_rmse(x_loaded, idft_approx(X_fft, m)) for m in M_values])
    valid_M = M_values[rmse_values <= RMSE_MAX]
    if valid_M.size > 0:
        M_opt = valid_M[0]
    else:
        raise ValueError('Не знайдено оптимальну кількість гармонік')
    x_m1 = idft_approx(X_fft, M1)
    rmse_m1 = rmse_values[M1 - 1]
    x_m2 = idft_approx(X_fft, M2)
    rmse_m2 = rmse_values[M2 - 1]
    x_opt = idft_approx(X_fft, M_opt)
    rmse_opt = rmse_values[M_opt - 1]


    


if __name__ == "__main__": main()