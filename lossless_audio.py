"""
Беззагубна компресия на аудио сигнали
=====================================
Реализация на FLAC-подобна схема:
  1. Блоково разделяне на сигнала
  2. Фиксирани линейни предиктори (ред 0..4)
  3. Rice (Golomb-Rice) кодиране на остатъците
 
"""
 
import numpy as np
import time
 
 
# ==========================================================================
# 1. ПРЕДСКАЗВАЩО КОДИРАНЕ (FLAC fixed predictors)
# ==========================================================================
#
# Предсказанията са основани на полиномни екстраполации:
#   ред 0:  p[n] = 0                                       -> res = x[n]
#   ред 1:  p[n] = x[n-1]                                  -> res = Δx (първа разлика)
#   ред 2:  p[n] = 2·x[n-1] - x[n-2]                       -> res = Δ²x
#   ред 3:  p[n] = 3·x[n-1] - 3·x[n-2] + x[n-3]            -> res = Δ³x
#   ред 4:  p[n] = 4·x[n-1] - 6·x[n-2] + 4·x[n-3] - x[n-4] -> res = Δ⁴x
#
# Колкото по-гладък е сигналът, толкова по-малки остатъци дава по-висок ред.
# Предсказването е точно (integer-only) и напълно обратимо.
 
def predict_residual(x: np.ndarray, order: int) -> np.ndarray:
    """Връща остатъчен сигнал res[n] = x[n] - p[n]."""
    x = x.astype(np.int64)
    n = len(x)
    res = np.zeros(n, dtype=np.int64)
 
    if order == 0:
        res[:] = x
    elif order == 1:
        res[0] = x[0]
        res[1:] = x[1:] - x[:-1]
    elif order == 2:
        res[:2] = x[:2]
        res[2:] = x[2:] - 2 * x[1:-1] + x[:-2]
    elif order == 3:
        res[:3] = x[:3]
        res[3:] = x[3:] - 3 * x[2:-1] + 3 * x[1:-2] - x[:-3]
    elif order == 4:
        res[:4] = x[:4]
        res[4:] = x[4:] - 4 * x[3:-1] + 6 * x[2:-2] - 4 * x[1:-3] + x[:-4]
    else:
        raise ValueError(f"Неподдържан ред на предиктора: {order}")
 
    return res
 
 
def restore_from_residual(res: np.ndarray, order: int) -> np.ndarray:
    """Обратна трансформация: възстановява оригиналния сигнал."""
    res = res.astype(np.int64)
    n = len(res)
    x = np.zeros(n, dtype=np.int64)
 
    if order == 0:
        x[:] = res
    else:
        x[:order] = res[:order]
        for i in range(order, n):
            if order == 1:
                p = x[i-1]
            elif order == 2:
                p = 2 * x[i-1] - x[i-2]
            elif order == 3:
                p = 3 * x[i-1] - 3 * x[i-2] + x[i-3]
            elif order == 4:
                p = 4 * x[i-1] - 6 * x[i-2] + 4 * x[i-3] - x[i-4]
            x[i] = res[i] + p
 
    return x.astype(np.int32)
 
 
# ==========================================================================
# 2. RICE КОДИРАНЕ
# ==========================================================================
#
# Остатъците имат разпределение, близко до двустранно геометрично (Laplace-like).
# Zig-zag мапинг ги превръща в неотрицателни числа:
#    0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, 2 -> 4, ...
#
# Rice(k) кодира u като:
#    q = u >> k   (кодирано унарно: q единици + една нула)
#    r = u & (2^k - 1)  (кодирано като k-битов binary)
# Обща дължина: q + 1 + k бита.
# Оптимален k ≈ log2( ln(2) · E[|res|] )
 
def zigzag_encode(n: np.ndarray) -> np.ndarray:
    return np.where(n >= 0, 2 * n, -2 * n - 1).astype(np.int64)
 
 
def rice_bits(residuals: np.ndarray, k: int) -> int:
    """Брой битове при Rice-кодиране с параметър k (без действително сглобяване на bitstream)."""
    u = zigzag_encode(residuals)
    q = u >> k
    return int(np.sum(q + 1 + k))
 
 
def optimal_rice_k(residuals: np.ndarray) -> tuple[int, int]:
    """Намира най-добрия k в малък диапазон около теоретичната оценка."""
    if len(residuals) == 0:
        return 0, 0
    u = zigzag_encode(residuals)
    mean_u = max(1.0, float(np.mean(u)))
    k_est = max(0, int(np.floor(np.log2(mean_u))))
    best_k = k_est
    best_bits = rice_bits(residuals, k_est)
    for k in range(max(0, k_est - 3), min(24, k_est + 5)):
        b = rice_bits(residuals, k)
        if b < best_bits:
            best_bits = b
            best_k = k
    return best_k, best_bits
 
 
# ==========================================================================
# 3. БЛОКОВА КОМПРЕСИЯ
# ==========================================================================
# Всеки блок избира независимо най-добрия ред на предиктора и оптимален k.
# Header на блок: 3 бита за реда (0..4) + 5 бита за k = 8 бита overhead.
 
HEADER_BITS_PER_BLOCK = 8
 
 
def compress(x: np.ndarray, block_size: int = 4096, sample_bits: int = 16):
    """
    Пълен compression pipeline.
    Връща: dict с compressed_bits, per-block choices, timing и ratio.
    """
    t0 = time.perf_counter()
 
    total_bits = 0
    orders = []
    ks = []
    residuals_all = []
 
    for i in range(0, len(x), block_size):
        block = x[i:i + block_size]
 
        best_bits = None
        best_order = 0
        best_k = 0
        best_res = None
 
        for order in range(5):
            res = predict_residual(block, order)
            k, bits = optimal_rice_k(res)
            if best_bits is None or bits < best_bits:
                best_bits = bits
                best_order = order
                best_k = k
                best_res = res
 
        total_bits += best_bits + HEADER_BITS_PER_BLOCK
        orders.append(best_order)
        ks.append(best_k)
        residuals_all.append(best_res)
 
    elapsed = time.perf_counter() - t0
 
    original_bits = len(x) * sample_bits
    ratio = original_bits / total_bits if total_bits else float('inf')
 
    return {
        'compressed_bits': total_bits,
        'original_bits': original_bits,
        'compression_ratio': ratio,
        'orders': orders,
        'ks': ks,
        'residuals': np.concatenate(residuals_all) if residuals_all else np.array([]),
        'time_s': elapsed,
    }
 
 
def decompress_verify(x: np.ndarray, block_size: int = 4096) -> bool:
    """
    Проверка за беззагубност: кодиране -> декодиране -> сравнение.
    Не изгражда реален bitstream, но инвертира предиктора, което е критичната стъпка.
    """
    for i in range(0, len(x), block_size):
        block = x[i:i + block_size].astype(np.int64)
        # Избираме същия най-добър ред
        best_bits = None
        best_order = 0
        for order in range(5):
            res = predict_residual(block, order)
            _, bits = optimal_rice_k(res)
            if best_bits is None or bits < best_bits:
                best_bits = bits
                best_order = order
        res = predict_residual(block, best_order)
        restored = restore_from_residual(res, best_order)
        if not np.array_equal(block.astype(np.int32), restored):
            return False
    return True
 
 
# ==========================================================================
# 4. ПОМОЩНИ МЕТРИКИ
# ==========================================================================
 
def shannon_entropy(samples: np.ndarray) -> float:
    """Ентропия на разпределението на отчетите (в битове/отчет)."""
    vals, counts = np.unique(samples, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))
 
 
def residual_entropy(residuals: np.ndarray) -> float:
    return shannon_entropy(residuals)
