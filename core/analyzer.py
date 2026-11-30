"""Статистический анализ бинарных последовательностей (по методике NIST SP 800-22).

Реализованы семь тестов; на вход каждый получает numpy-массив из нулей и единиц:

* Frequency (Monobit)    — баланс нулей и единиц (NIST 2.1);
* Block Frequency        — баланс внутри блоков (NIST 2.2);
* Runs                   — число серий из одинаковых бит (NIST 2.3);
* Longest Run of Ones    — самая длинная серия единиц в блоке (NIST 2.4);
* Shannon Entropy        — энтропия Шеннона по m-битным символам;
* Autocorrelation        — корреляция последовательности со сдвигом на lag
                           (Handbook of Applied Cryptography, 5.4.4);
* Chi-Square             — χ² равномерности m-битных символов.

Решение «последовательность случайна» принимается при p-value >= alpha
(по умолчанию 0.01, как в NIST).

ВАЖНО: тесты лишь отсеивают явные дефекты и не доказывают криптостойкость.
Кроме того, при alpha = 0.01 даже идеальный генератор проваливает отдельный
тест примерно в 1% запусков, а хотя бы один из семи тестов — заметно чаще.
Поэтому один провал на одной последовательности ещё не доказывает дефект генератора:
NIST рекомендует проверять множество последовательностей и смотреть долю прошедших.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.special import erfc, gammaincc
from scipy.stats import chi2, norm

DEFAULT_ALPHA: float = 0.01
"""Уровень значимости по умолчанию (порог p-value, как в NIST)."""

MIN_BITS_GENERAL: int = 100
"""Минимальная длина для большинства тестов (рекомендация NIST)."""

MIN_BITS_LONGEST_RUN: int = 128
"""Минимальная длина для теста самой длинной серии единиц."""

MIN_PAIRS_AUTOCORRELATION: int = 100
"""Минимальное число пар (b[i], b[i+lag]) для теста автокорреляции."""

MIN_EXPECTED_COUNT: int = 5
"""Минимальное ожидаемое число символов в ячейке для χ²-приближения."""

MAX_SYMBOL_BITS: int = 16
"""Максимальная длина символа (в битах) для тестов энтропии и χ²."""

NAME_FREQUENCY = "Frequency (Monobit)"
NAME_BLOCK_FREQUENCY = "Block Frequency"
NAME_RUNS = "Runs"
NAME_LONGEST_RUN = "Longest Run of Ones"
NAME_ENTROPY = "Shannon Entropy"
NAME_AUTOCORRELATION = "Autocorrelation"
NAME_CHI_SQUARE = "Chi-Square"

# Параметры теста самой длинной серии единиц (NIST 2.4):
# длина блока M -> (нижняя граница класса, верхняя граница класса, вероятности классов).
# Крайние классы собирают «≤ нижней» и «≥ верхней» границы.
_LONGEST_RUN_TABLE: dict[int, tuple[int, int, tuple[float, ...]]] = {
    8: (1, 4, (0.21484375, 0.3671875, 0.23046875, 0.1875)),
    128: (4, 9, (0.1174035788, 0.242955959, 0.249363483, 0.17517706, 0.102701071, 0.112398847)),
    10_000: (10, 16, (0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727)),
}


class SequenceTooShortError(ValueError):
    """Последовательность слишком коротка для применения теста.

    Attributes:
        test_name: Название теста.
        required: Минимально необходимая длина в битах.
        actual: Фактическая длина в битах.
    """

    def __init__(self, test_name: str, required: int, actual: int) -> None:
        self.test_name = test_name
        self.required = required
        self.actual = actual
        super().__init__(
            f"Тест «{test_name}» неприменим: последовательность слишком короткая "
            f"(нужно не менее {required} бит, получено {actual})"
        )


@dataclass(frozen=True)
class TestResult:
    """Результат одного статистического теста.

    Attributes:
        name: Название теста.
        statistic: Значение тестовой статистики.
        p_value: p-value (None, если для теста не определено).
        passed: Пройден ли тест (p-value >= alpha).
        description: Краткое описание теста и использованных параметров.
    """

    __test__ = False  # чтобы pytest не принимал класс за тестовый

    name: str
    statistic: float
    p_value: float | None
    passed: bool
    description: str


@dataclass(frozen=True)
class SkippedTest:
    """Тест, который не удалось применить.

    Attributes:
        name: Название теста.
        reason: Понятное объяснение причины.
        min_length: Минимально необходимая длина в битах.
    """

    name: str
    reason: str
    min_length: int


@dataclass(frozen=True)
class AnalysisSummary:
    """Результаты запуска всех тестов и сводка.

    Attributes:
        n_bits: Длина проанализированной последовательности.
        alpha: Использованный уровень значимости.
        results: Результаты применимых тестов.
        skipped: Неприменимые тесты (последовательность слишком короткая).
    """

    n_bits: int
    alpha: float
    results: list[TestResult] = field(default_factory=list)
    skipped: list[SkippedTest] = field(default_factory=list)

    @property
    def n_passed(self) -> int:
        """Число пройденных тестов."""
        return sum(1 for r in self.results if r.passed)

    @property
    def n_failed(self) -> int:
        """Число проваленных тестов."""
        return sum(1 for r in self.results if not r.passed)

    @property
    def all_passed(self) -> bool:
        """True, если выполнен хотя бы один тест и ни один не провален."""
        return bool(self.results) and self.n_failed == 0

    def format_report(self) -> str:
        """Сформировать текстовый отчёт.

        Returns:
            Многострочная строка с результатами, пропущенными тестами и итогом.
        """
        lines = [f"Анализ последовательности: {self.n_bits} бит, уровень значимости α = {self.alpha:g}"]
        lines.append("-" * 72)
        for r in self.results:
            verdict = "ПРОЙДЕН " if r.passed else "ПРОВАЛЕН"
            p_text = "—" if r.p_value is None else f"{r.p_value:.6f}"
            lines.append(f"[{verdict}] {r.name:<22} статистика = {r.statistic:<12.5f} p = {p_text}")
        if self.skipped:
            lines.append("Неприменимые тесты:")
            lines.extend(f"  - {s.reason}" for s in self.skipped)
        lines.append("-" * 72)
        lines.append(
            f"Итого: пройдено {self.n_passed} из {len(self.results)}, провалено {self.n_failed}, "
            f"не применено {len(self.skipped)}"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def _prepare(bits: np.ndarray) -> np.ndarray:
    """Проверить входную последовательность и привести её к uint8.

    Args:
        bits: Одномерный массив из нулей и единиц (целый или bool).

    Returns:
        Массив dtype uint8.

    Raises:
        TypeError: Если передан не numpy.ndarray.
        ValueError: Если массив не одномерный, пустой, не целочисленный
            или содержит значения, отличные от 0 и 1.
    """
    if not isinstance(bits, np.ndarray):
        raise TypeError(f"Ожидался numpy.ndarray, получено: {type(bits).__name__}")
    if bits.ndim != 1:
        raise ValueError(f"Ожидался одномерный массив, получена размерность: {bits.ndim}")
    if bits.size == 0:
        raise ValueError("Пустая последовательность бит")
    if bits.dtype.kind not in "biu":
        raise ValueError(f"Ожидался целочисленный или bool массив, получен dtype: {bits.dtype}")
    if bits.min() < 0 or bits.max() > 1:
        raise ValueError("Массив должен содержать только значения 0 и 1")
    return bits.astype(np.uint8, copy=False)


def _check_alpha(alpha: float) -> float:
    """Проверить уровень значимости.

    Raises:
        ValueError: Если alpha не число из интервала (0, 1).
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha должно быть числом, получено: {type(alpha).__name__}")
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValueError(f"alpha должно быть в интервале (0, 1), получено: {alpha}")
    return value


def _check_int(name: str, value: object, minimum: int, maximum: int | None = None) -> int:
    """Проверить целочисленный параметр и диапазон.

    Raises:
        ValueError: Если значение не целое или вне диапазона.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} должно быть целым числом, получено: {type(value).__name__}")
    if value < minimum or (maximum is not None and value > maximum):
        upper = "∞" if maximum is None else str(maximum)
        raise ValueError(f"{name} должно быть в диапазоне {minimum}..{upper}, получено: {value}")
    return int(value)


def _require_length(test_name: str, n: int, minimum: int) -> None:
    """Убедиться, что последовательность достаточно длинная.

    Raises:
        SequenceTooShortError: Если ``n`` меньше ``minimum``.
    """
    if n < minimum:
        raise SequenceTooShortError(test_name, minimum, n)


def _make_result(
    name: str,
    statistic: float,
    p_value: float,
    alpha: float,
    description: str,
) -> TestResult:
    """Собрать результат теста; тест пройден при p_value >= alpha."""
    return TestResult(
        name=name,
        statistic=float(statistic),
        p_value=float(p_value),
        passed=bool(p_value >= alpha),
        description=description,
    )


def _resolve_symbol_bits(test_name: str, n: int, symbol_bits: int | None) -> int:
    """Выбрать длину символа m для тестов энтропии и χ².

    Если ``symbol_bits`` не задана, берётся наибольшее m ≤ 8, при котором
    ожидаемое число символов в каждой из 2**m ячеек не меньше 5.

    Raises:
        ValueError: Если ``symbol_bits`` вне диапазона 1..16.
        SequenceTooShortError: Если последовательность слишком короткая.
    """
    _require_length(test_name, n, MIN_BITS_GENERAL)
    if symbol_bits is None:
        for m in range(8, 1, -1):
            if n // m >= MIN_EXPECTED_COUNT * (1 << m):
                return m
        return 1
    m = _check_int("symbol_bits", symbol_bits, 1, MAX_SYMBOL_BITS)
    _require_length(test_name, n, m * MIN_EXPECTED_COUNT * (1 << m))
    return m


def _symbol_counts(bits: np.ndarray, symbol_bits: int) -> tuple[np.ndarray, int]:
    """Посчитать частоты m-битных символов (неперекрывающиеся блоки).

    Args:
        bits: Последовательность бит (uint8).
        symbol_bits: Длина символа m.

    Returns:
        Массив из 2**m частот и число символов.
    """
    n_symbols = bits.size // symbol_bits
    blocks = bits[: n_symbols * symbol_bits].reshape(n_symbols, symbol_bits)
    values = np.zeros(n_symbols, dtype=np.int64)
    for column in range(symbol_bits):
        values = (values << 1) | blocks[:, column]
    return np.bincount(values, minlength=1 << symbol_bits), n_symbols


def _longest_run_of_ones(row: np.ndarray) -> int:
    """Длина самой длинной серии единиц в одномерном массиве 0/1."""
    padded = np.concatenate(([0], row.astype(np.int8), [0]))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int((ends - starts).max()) if starts.size else 0


# ---------------------------------------------------------------------------
# Тесты
# ---------------------------------------------------------------------------

def frequency_test(bits: np.ndarray, alpha: float = DEFAULT_ALPHA) -> TestResult:
    """Частотный (монобитный) тест, NIST 2.1.

    Проверяет, что доля единиц близка к 1/2. Статистика:
    ``s_obs = |Σ(2·b − 1)| / √n``, p-value = ``erfc(s_obs / √2)``.

    Args:
        bits: Последовательность 0/1.
        alpha: Уровень значимости.

    Returns:
        Результат теста.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если ``bits`` или ``alpha`` некорректны.
        SequenceTooShortError: Если бит меньше 100.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)
    n = arr.size
    _require_length(NAME_FREQUENCY, n, MIN_BITS_GENERAL)

    ones = int(np.count_nonzero(arr))
    s_obs = abs(2 * ones - n) / math.sqrt(n)
    p_value = float(erfc(s_obs / math.sqrt(2)))
    description = (
        "Баланс нулей и единиц во всей последовательности (NIST 2.1). "
        f"Единиц: {ones} из {n} ({ones / n:.4f}); ожидается ≈ 0.5."
    )
    return _make_result(NAME_FREQUENCY, s_obs, p_value, alpha, description)


def block_frequency_test(
    bits: np.ndarray,
    block_size: int | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> TestResult:
    """Частотный тест внутри блоков, NIST 2.2.

    Последовательность делится на N блоков по M бит (остаток отбрасывается).
    Статистика: ``χ² = 4M · Σ(π_i − 1/2)²``, p-value = ``igamc(N/2, χ²/2)``.

    Args:
        bits: Последовательность 0/1.
        block_size: Длина блока M (2 и более). По умолчанию
            ``max(20, n // 100 + 1)`` — это удовлетворяет рекомендациям NIST
            (M ≥ 20, M > 0.01·n, N < 100).
        alpha: Уровень значимости.

    Returns:
        Результат теста.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если параметры некорректны.
        SequenceTooShortError: Если бит меньше 100 или меньше одного блока.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)
    n = arr.size
    _require_length(NAME_BLOCK_FREQUENCY, n, MIN_BITS_GENERAL)

    if block_size is None:
        m = max(20, n // 100 + 1)
    else:
        m = _check_int("block_size", block_size, 2)
        _require_length(NAME_BLOCK_FREQUENCY, n, m)
    n_blocks = n // m

    proportions = arr[: n_blocks * m].reshape(n_blocks, m).mean(axis=1)
    chi_square = float(4 * m * np.sum((proportions - 0.5) ** 2))
    p_value = float(gammaincc(n_blocks / 2, chi_square / 2))
    description = (
        "Баланс единиц внутри блоков одинаковой длины (NIST 2.2). "
        f"Размер блока M = {m}, число блоков N = {n_blocks}."
    )
    return _make_result(NAME_BLOCK_FREQUENCY, chi_square, p_value, alpha, description)


def runs_test(bits: np.ndarray, alpha: float = DEFAULT_ALPHA) -> TestResult:
    """Тест на серии, NIST 2.3.

    Считает общее число серий (непрерывных участков одинаковых бит) ``V``.
    Предусловие NIST: ``|π − 1/2| < 2/√n``, где π — доля единиц; иначе тест
    не проводится и последовательность признаётся неслучайной (p-value = 0).
    Статистика: ``|V − 2nπ(1−π)| / (2√(2n)·π(1−π))``, p-value = ``erfc(статистика)``.

    Args:
        bits: Последовательность 0/1.
        alpha: Уровень значимости.

    Returns:
        Результат теста.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если ``bits`` или ``alpha`` некорректны.
        SequenceTooShortError: Если бит меньше 100.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)
    n = arr.size
    _require_length(NAME_RUNS, n, MIN_BITS_GENERAL)

    pi = int(np.count_nonzero(arr)) / n
    tau = 2 / math.sqrt(n)
    if abs(pi - 0.5) >= tau:
        description = (
            "Число серий из одинаковых бит (NIST 2.3). Предусловие не выполнено: "
            f"|π − 1/2| = {abs(pi - 0.5):.4f} ≥ τ = {tau:.4f}; тест не проводился, "
            "последовательность признана неслучайной (p-value = 0)."
        )
        return _make_result(NAME_RUNS, abs(pi - 0.5), 0.0, alpha, description)

    v_obs = 1 + int(np.count_nonzero(arr[1:] != arr[:-1]))
    spread = pi * (1 - pi)
    statistic = abs(v_obs - 2 * n * spread) / (2 * math.sqrt(2 * n) * spread)
    p_value = float(erfc(statistic))
    description = (
        "Число серий (смен значения бита) (NIST 2.3). "
        f"Серий: {v_obs}; ожидается ≈ {2 * n * spread:.1f}."
    )
    return _make_result(NAME_RUNS, statistic, p_value, alpha, description)


def longest_run_test(bits: np.ndarray, alpha: float = DEFAULT_ALPHA) -> TestResult:
    """Тест самой длинной серии единиц в блоке, NIST 2.4.

    Длина блока M выбирается по длине последовательности: 8 бит (n ≥ 128),
    128 бит (n ≥ 6272) или 10 000 бит (n ≥ 750 000). Для каждого блока
    находится самая длинная серия единиц, блоки распределяются по классам,
    сравнение с теоретическими вероятностями — через χ².

    Args:
        bits: Последовательность 0/1.
        alpha: Уровень значимости.

    Returns:
        Результат теста.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если ``bits`` или ``alpha`` некорректны.
        SequenceTooShortError: Если бит меньше 128.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)
    n = arr.size
    _require_length(NAME_LONGEST_RUN, n, MIN_BITS_LONGEST_RUN)

    if n >= 750_000:
        m = 10_000
    elif n >= 6_272:
        m = 128
    else:
        m = 8
    low, high, probabilities = _LONGEST_RUN_TABLE[m]
    n_blocks = n // m

    blocks = arr[: n_blocks * m].reshape(n_blocks, m)
    longest = np.array([_longest_run_of_ones(row) for row in blocks])
    classes = np.clip(longest, low, high) - low
    observed = np.bincount(classes, minlength=len(probabilities))
    expected = n_blocks * np.asarray(probabilities)
    chi_square = float(np.sum((observed - expected) ** 2 / expected))
    p_value = float(gammaincc((len(probabilities) - 1) / 2, chi_square / 2))
    description = (
        "Самая длинная серия единиц в блоках (NIST 2.4). "
        f"Размер блока M = {m}, число блоков N = {n_blocks}."
    )
    return _make_result(NAME_LONGEST_RUN, chi_square, p_value, alpha, description)


def shannon_entropy_test(
    bits: np.ndarray,
    symbol_bits: int | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> TestResult:
    """Энтропия Шеннона по m-битным символам.

    Последовательность делится на символы по m бит, считается эмпирическая
    энтропия ``H = −Σ p·log2(p)``. Статистика — энтропия на бит, ``H / m``
    (для идеальной последовательности близка к 1).

    Выборочная энтропия всегда немного ниже максимума, поэтому фиксированный
    порог вроде 0.99 для коротких данных был бы неверным. Здесь p-value получен
    из приближения: при равномерности ``2·N·ln2·(m − H) ~ χ²(2^m − 1)``,
    где N — число символов. Это тот же эффект, что проверяет Chi-Square, только
    выраженный через энтропию, поэтому результаты двух тестов тесно связаны.

    Args:
        bits: Последовательность 0/1.
        symbol_bits: Длина символа m (1–16). По умолчанию — наибольшее m ≤ 8,
            при котором в каждой из 2**m ячеек ожидается не менее 5 символов.
        alpha: Уровень значимости.

    Returns:
        Результат теста.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если параметры некорректны.
        SequenceTooShortError: Если последовательность слишком короткая.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)
    m = _resolve_symbol_bits(NAME_ENTROPY, arr.size, symbol_bits)

    counts, n_symbols = _symbol_counts(arr, m)
    probabilities = counts[counts > 0] / n_symbols
    entropy = max(0.0, float(-np.sum(probabilities * np.log2(probabilities))))
    deficit = max(0.0, m - entropy)
    g_statistic = 2 * n_symbols * math.log(2) * deficit
    p_value = float(chi2.sf(g_statistic, (1 << m) - 1))
    description = (
        f"Энтропия Шеннона по {m}-битным символам: H = {entropy:.4f} бит "
        f"из {m} возможных (число символов {n_symbols}). Статистика — энтропия на бит."
    )
    return _make_result(NAME_ENTROPY, entropy / m, p_value, alpha, description)


def autocorrelation_test(
    bits: np.ndarray,
    lag: int = 1,
    alpha: float = DEFAULT_ALPHA,
) -> TestResult:
    """Тест автокорреляции со сдвигом ``lag`` (Handbook of Applied Cryptography, 5.4.4).

    ``A(d) = Σ (b[i] XOR b[i+d])`` по ``n − d`` парам. Для случайной
    последовательности ``A(d)`` примерно равна ``(n − d) / 2``. Статистика
    ``X = 2·(A − (n − d)/2) / √(n − d)`` приближённо нормальна N(0, 1),
    p-value двустороннее: ``erfc(|X| / √2)``.

    Args:
        bits: Последовательность 0/1.
        lag: Сдвиг d (1 и более).
        alpha: Уровень значимости.

    Returns:
        Результат теста.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если параметры некорректны.
        SequenceTooShortError: Если пар ``n − lag`` меньше 100.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)
    lag = _check_int("lag", lag, 1)
    n = arr.size
    _require_length(NAME_AUTOCORRELATION, n, lag + MIN_PAIRS_AUTOCORRELATION)

    pairs = n - lag
    differing = int(np.count_nonzero(arr[:-lag] != arr[lag:]))
    statistic = 2 * (differing - pairs / 2) / math.sqrt(pairs)
    p_value = float(erfc(abs(statistic) / math.sqrt(2)))
    description = (
        f"Автокорреляция при сдвиге lag = {lag}. Различающихся пар: {differing} из {pairs}; "
        "ожидается ≈ половина."
    )
    return _make_result(NAME_AUTOCORRELATION, statistic, p_value, alpha, description)


def chi_square_test(
    bits: np.ndarray,
    symbol_bits: int | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> TestResult:
    """Критерий χ² равномерности распределения m-битных символов.

    Статистика ``χ² = Σ (O_i − E)² / E``, где ``E = N / 2^m``, число степеней
    свободы ``2^m − 1``. Как и в NIST, провалом считается только слишком
    большое χ² (p-value < alpha).

    Args:
        bits: Последовательность 0/1.
        symbol_bits: Длина символа m (1–16). По умолчанию — наибольшее m ≤ 8,
            при котором в каждой ячейке ожидается не менее 5 символов.
        alpha: Уровень значимости.

    Returns:
        Результат теста.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если параметры некорректны.
        SequenceTooShortError: Если последовательность слишком короткая.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)
    m = _resolve_symbol_bits(NAME_CHI_SQUARE, arr.size, symbol_bits)

    counts, n_symbols = _symbol_counts(arr, m)
    expected = n_symbols / (1 << m)
    chi_square = float(np.sum((counts - expected) ** 2 / expected))
    p_value = float(chi2.sf(chi_square, (1 << m) - 1))
    description = (
        f"Равномерность {m}-битных символов (степеней свободы {(1 << m) - 1}, "
        f"символов {n_symbols}, ожидается по {expected:.1f} на ячейку)."
    )
    return _make_result(NAME_CHI_SQUARE, chi_square, p_value, alpha, description)


# ---------------------------------------------------------------------------
# Запуск всех тестов
# ---------------------------------------------------------------------------

def run_all(
    bits: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    block_size: int | None = None,
    symbol_bits: int | None = None,
    autocorr_lag: int = 1,
) -> AnalysisSummary:
    """Запустить все тесты и собрать сводку.

    Слишком короткая последовательность не приводит к ошибке: неприменимые
    тесты попадают в ``summary.skipped`` с понятным объяснением и
    минимальной длиной, остальные выполняются.

    Args:
        bits: Последовательность 0/1.
        alpha: Уровень значимости.
        block_size: Размер блока для Block Frequency (None — автоматически).
        symbol_bits: Длина символа для Shannon Entropy и Chi-Square (None — автоматически).
        autocorr_lag: Сдвиг для теста автокорреляции.

    Returns:
        Сводка: список результатов, список пропущенных тестов и счётчики.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если ``bits`` или параметры тестов некорректны.
    """
    arr = _prepare(bits)
    alpha = _check_alpha(alpha)

    runners: list[tuple[str, Callable[[], TestResult]]] = [
        (NAME_FREQUENCY, lambda: frequency_test(arr, alpha)),
        (NAME_BLOCK_FREQUENCY, lambda: block_frequency_test(arr, block_size, alpha)),
        (NAME_RUNS, lambda: runs_test(arr, alpha)),
        (NAME_LONGEST_RUN, lambda: longest_run_test(arr, alpha)),
        (NAME_ENTROPY, lambda: shannon_entropy_test(arr, symbol_bits, alpha)),
        (NAME_AUTOCORRELATION, lambda: autocorrelation_test(arr, autocorr_lag, alpha)),
        (NAME_CHI_SQUARE, lambda: chi_square_test(arr, symbol_bits, alpha)),
    ]

    results: list[TestResult] = []
    skipped: list[SkippedTest] = []
    for name, runner in runners:
        try:
            results.append(runner())
        except SequenceTooShortError as exc:
            skipped.append(SkippedTest(name=name, reason=str(exc), min_length=exc.required))
    return AnalysisSummary(n_bits=int(arr.size), alpha=alpha, results=results, skipped=skipped)


# ---------------------------------------------------------------------------
# Автокорреляция по набору сдвигов и графики
# ---------------------------------------------------------------------------

def autocorrelation_profile(bits: np.ndarray, max_lag: int = 32) -> np.ndarray:
    """Коэффициенты автокорреляции r(d) для d = 1..max_lag.

    Биты отображаются в ±1, ``r(d)`` — среднее произведение ``x[i]·x[i+d]``.
    Для случайной последовательности ``r(d)`` ≈ N(0, 1/(n − d)).

    Args:
        bits: Последовательность 0/1.
        max_lag: Наибольший сдвиг (1 и более).

    Returns:
        Массив float длиной ``max_lag``.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если ``bits`` или ``max_lag`` некорректны, либо
            последовательность не длиннее ``max_lag + 1`` бит.
    """
    arr = _prepare(bits)
    max_lag = _check_int("max_lag", max_lag, 1)
    n = arr.size
    if n < max_lag + 2:
        raise ValueError(f"Для max_lag = {max_lag} нужно не менее {max_lag + 2} бит, получено {n}")
    signs = 2 * arr.astype(np.int64) - 1
    return np.array([float(signs[:-d] @ signs[d:]) / (n - d) for d in range(1, max_lag + 1)])


def plot_results(
    bits: np.ndarray,
    summary: AnalysisSummary,
    max_lag: int = 32,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Построить три графика: гистограмму 0/1, автокорреляцию и p-value тестов.

    Args:
        bits: Проанализированная последовательность 0/1.
        summary: Сводка, полученная от ``run_all``.
        max_lag: Наибольший сдвиг на графике автокорреляции (уменьшается
            автоматически для коротких последовательностей).
        title: Заголовок рисунка (по умолчанию — длина последовательности).
        save_path: Если задан, рисунок сохраняется в этот файл (PNG и т.п.).
        show: Показать окно (блокирует выполнение до закрытия; нужен pyplot
            и графический бэкенд). Для встраивания в CustomTkinter оставьте False
            и используйте возвращённый Figure.

    Returns:
        Объект matplotlib ``Figure``.

    Raises:
        TypeError: Если ``bits`` не numpy.ndarray.
        ValueError: Если ``bits`` или ``max_lag`` некорректны.
        OSError: Если не удалось сохранить файл.
    """
    arr = _prepare(bits)
    max_lag = _check_int("max_lag", max_lag, 1)
    n = arr.size
    if n < 3:
        raise ValueError("Для построения графиков нужно не менее 3 бит")
    lag_limit = min(max_lag, n - 2)

    if show:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(15, 4.8))
    else:
        fig = Figure(figsize=(15, 4.8))

    good, bad, neutral = "#2e7d32", "#c62828", "#546e7a"

    # 1. Гистограмма 0/1
    ax_hist = fig.add_subplot(1, 3, 1)
    counts = np.bincount(arr, minlength=2)
    bars = ax_hist.bar(["0", "1"], counts, color=[neutral, neutral])
    ax_hist.bar_label(bars, padding=2)
    ax_hist.axhline(n / 2, linestyle="--", color="black", linewidth=1, label="ожидание n/2")
    ax_hist.set_ylim(0, max(int(counts.max()), n / 2) * 1.12)
    ax_hist.set_title("Гистограмма 0/1")
    ax_hist.set_ylabel("Количество")
    ax_hist.legend(loc="lower right", fontsize=8)

    # 2. Автокорреляция с доверительной полосой уровня alpha
    ax_acf = fig.add_subplot(1, 3, 2)
    lags = np.arange(1, lag_limit + 1)
    profile = autocorrelation_profile(arr, lag_limit)
    bound = norm.isf(summary.alpha / 2) / np.sqrt(n - lags)
    ax_acf.fill_between(lags, -bound, bound, color=neutral, alpha=0.18,
                        label=f"допуск для α = {summary.alpha:g}")
    ax_acf.bar(lags, profile, color=[bad if abs(r) > b else good for r, b in zip(profile, bound)])
    ax_acf.axhline(0, color="black", linewidth=0.8)
    ax_acf.set_title("Автокорреляция r(d)")
    ax_acf.set_xlabel("Сдвиг d")
    ax_acf.set_ylabel("r(d)")
    ax_acf.legend(loc="upper right", fontsize=8)

    # 3. p-value тестов
    ax_p = fig.add_subplot(1, 3, 3)
    with_p = [r for r in summary.results if r.p_value is not None]
    if with_p:
        positions = np.arange(len(with_p))
        ax_p.barh(positions, [r.p_value for r in with_p],
                  color=[good if r.passed else bad for r in with_p])
        ax_p.set_yticks(positions)
        ax_p.set_yticklabels([r.name for r in with_p], fontsize=8)
        ax_p.invert_yaxis()
        ax_p.axvline(summary.alpha, linestyle="--", color="black", linewidth=1,
                     label=f"порог α = {summary.alpha:g}")
        ax_p.set_xlim(0, 1)
        ax_p.set_xlabel("p-value")
        ax_p.legend(loc="lower right", fontsize=8)
    else:
        ax_p.text(0.5, 0.5, "Нет применимых тестов", ha="center", va="center",
                  transform=ax_p.transAxes)
        ax_p.set_axis_off()
    ax_p.set_title("p-value тестов")

    fig.suptitle(title if title is not None else f"Анализ последовательности: {n} бит")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(Path(save_path), dpi=150)
    if show:
        plt.show()
    return fig