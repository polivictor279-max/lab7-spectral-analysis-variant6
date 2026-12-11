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

    #Реалізовано базовий випадок та рекурсивне розбиття на парні і непарні елементи
    if N <= 1:
        return x.astype(np.complex128)
    
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N)

    #Об'єднуємо результат з поправкою на "зсув"
    return np.concatenate([even + factor * odd, even - factor * odd])


def calc_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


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
        f"Fourier Transform reference match:\n"
        f"  dft_matrix: {np.allclose(X_dft, X_ref)}\n"
        f"  dft_matrix max error: {max_err_dft:.2e}\n"
        f"  fft_recursive: {np.allclose(X_fft, X_ref)}\n"
        f"  fft_recursive max error: {max_err_fft:.2e}"
    )
    N_bench = 1024
    runs = 50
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


    #Створення графіків
    fig, axes = plt.subplot_mosaic([['top', 'top'],
                                    ['left', 'innerA'],
                                    ['left', 'innerB']], 
                                    layout='constrained')
    fig.suptitle('Спектральний аналіз', fontweight="bold")

    #Графік вихідного сигналу та апроксимацій
    axes['top'].set_title("Часова область: вхідний сигнал та апроксимація рядом Фур'є")
    axes['top'].set_xlabel('Час t, с')
    axes['top'].set_ylabel('Напруга U, В')
    axes['top'].plot(
        t_loaded, x_loaded, ".", 
        color="gray", markersize=6, alpha=0.6, zorder=1, 
        label="Вхідний сигнал (з шумом)"
    )
    axes['top'].plot(
        t, x_m1, "--", 
        color="y", alpha=0.5, zorder=2, 
        label=f"M1 = {M1} (RMSE = {rmse_m1:.2f} В)"
    )
    axes['top'].plot(
        t, x_m2, "-.", 
        color="b", alpha=0.5, zorder=3, 
        label=f"M2 = {M2} (RMSE = {rmse_m2:.2f} В)"
    )
    axes['top'].plot(
        t, x_opt, 
        color="k", linewidth=2, alpha=0.9, zorder=4, 
        label=f"M_opt = {M_opt} (RMSE = {rmse_opt:.2f} В)"
    )
    axes['top'].legend(loc="lower left")


    #Визначення частот та амплітуд
    fs = N / T
    half = N // 2 + 1
    freqs = np.arange(half) * fs / N
    amplitudes = np.abs(X_fft[:half]) / N
    amplitudes[1:-1] *= 2

    #Графік амплітудного спектру
    axes['left'].set_title(f'Амплітудний спектр сигналу (0 - {int(fs / 2)} Гц)')
    axes['left'].set_xlim(-1, fs / 2 + 1)
    axes['left'].set_xlabel("Частота f, Гц")
    axes['left'].set_ylabel("Амплітуда A, В")
    axes['left'].bar(
        freqs, amplitudes, 
        width=0.8, color="g", edgecolor="k", linewidth=0.5
    )

    #Пошук основної гармоніки та її амплітуди
    main_idx = np.argmax(amplitudes[1:]) + 1
    f_main = freqs[main_idx]
    a_main = amplitudes[main_idx]

    #Анотація до основної частоти
    axes['left'].annotate(
        f"f1 = {f_main:.0f} Гц\n(A = {a_main:.2f} В)",
        xy=(f_main, a_main),
        xytext=(f_main + 12, a_main * 0.92),
        arrowprops=dict(arrowstyle="->", color="k", lw=1.5),
        fontweight="bold",
        color="k",
    )
    info_text = (
        f"Верифікація (N = {N}):\n"
        f" - Збіг ДПФ з np.fft.fft: {np.allclose(X_dft, X_ref)}\n"
        f" - Збіг ШПФ з np.fft.fft: {np.allclose(X_fft, X_ref)}\n"
        f"Швидкодія (N = {N_bench}):\n"
        f" - Час ДПФ: {t_dft:.1f} мс | ШПФ: {t_fft:.1f} мс\n"
        f" - Прискорення ШПФ: {speedup:.1f}x"
    )
    axes["left"].text(
        0.97, 0.96, info_text,
        #Відлік у відносні координати рамки графіка
        transform=axes["left"].transAxes, 
        horizontalalignment="right", verticalalignment="top", multialignment="left",
        #Оформлення рамки
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="b", alpha=0.6),
    )

    
    #Графік залежності похибки RMSE від кількості гармонік
    axes['innerA'].set_title('Похибка апроксимації залежно від кількості гармонік')
    axes['innerA'].set_xlabel('Кількість гармонік M')
    axes['innerA'].set_ylabel('RMSE, В (log)')
    axes['innerA'].set_yscale('log')

    #Крива похибки RMSE(M)
    axes['innerA'].plot(
        M_values, rmse_values,
        color="b", linewidth=1.8, zorder=2,
        label="RMSE(M)"
    )

    #Горизонтальна лінія порогового рівня RMSE_MAX
    axes['innerA'].axhline(
        RMSE_MAX,
        color="r", linestyle="--", linewidth=1.5, zorder=1,
        label=f"Поріг ({RMSE_MAX:.2f} В)"
    )

    #Точка оптимальної кількості гармонік M_opt
    axes['innerA'].plot(
        M_opt, rmse_opt, "o",
        color="r", markersize=6, zorder=3
    )

    #Анотація оптимальної точки M_opt
    axes['innerA'].annotate(
        f"M_opt = {M_opt}\n(RMSE = {rmse_opt:.4f} В)",
        xy=(M_opt, rmse_opt),
        xytext=(15, -60),
        #змінює точку відліку на xy
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="k", lw=1.5),
        fontweight="bold",
        color="k",
    )

    axes['innerA'].legend(loc="lower left")


    #Обчислення залишків апроксимації та їх стандартного відхилення
    e = x_loaded - x_opt
    sigma_e = np.std(e)

    #Графік розподілу залишків
    axes['innerB'].set_title(f'Розподіл залишків при M_opt = {M_opt}')
    axes['innerB'].set_xlabel('Залишок e, В')
    axes['innerB'].set_ylabel('Щільність')

    #Гістограма залишків
    axes['innerB'].hist(
        e, bins=18, density=True,
        color="b", edgecolor="w", alpha=0.75, zorder=1,
        label="Залишки e"
    )

    #Теоретична крива нормального розподілу N(0, sigma_e^2)
    e_grid = np.linspace(e.min() - 0.05, e.max() + 0.05, 200)
    #Функція густини ймовірності
    pdf = (1.0 / (sigma_e * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (e_grid / sigma_e) ** 2)
    axes['innerB'].plot(
        e_grid, pdf,
        color="r", linewidth=2, zorder=2,
        label=f"N(0, {sigma_e:.2f}²)"
    )

    axes['innerB'].legend(loc="upper right")

    #Збереження та відображення графіків
    fig.savefig("fourier_analysis_report.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()