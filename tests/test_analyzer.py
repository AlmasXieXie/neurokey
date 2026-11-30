"""Тесты статистического анализатора (core.analyzer)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from core.analyzer import (
    DEFAULT_ALPHA,
    AnalysisSummary,
    SequenceTooShortError,
    TestResult,
    autocorrelation_profile,
    autocorrelation_test,
    block_frequency_test,
    chi_square_test,
    frequency_test,
    longest_run_test,
    plot_results,
    run_all,
    runs_test,
    shannon_entropy_test,
)

# Первые 100 бит двоичного разложения числа π — входные данные примеров NIST SP 800-22.
NIST_PI_BITS = (
    "1100100100001111110110101010001000100001011010001100001000110100"
    "110001001100011001100010100010111000"
)

ALL_TESTS = [
    frequency_test,
    block_frequency_test,
    runs_test,
    longest_run_test,
    shannon_entropy_test,
    autocorrelation_test,
    chi_square_test,
]


def _bits_from_string(text: str) -> np.ndarray:
    """Превратить строку из '0' и '1' в массив uint8."""
    return np.array([int(char) for char in text], dtype=np.uint8)


def _random_bits(n: int, seed: int) -> np.ndarray:
    """Воспроизводимая случайная последовательность (не для криптографии)."""
    return np.random.default_rng(seed).integers(0, 2, n, dtype=np.uint8)


def _urandom_bits(n_bits: int) -> np.ndarray:
    """Последовательность бит из os.urandom (n_bits кратно 8)."""
    return np.unpackbits(np.frombuffer(os.urandom(n_bits // 8), dtype=np.uint8))


# ---------------------------------------------------------------------------
# Проверка по известным ответам из NIST SP 800-22
# ---------------------------------------------------------------------------

def test_frequency_nist_example() -> None:
    """Пример NIST 2.1.8: s_obs = 1.6, p-value = 0.109599."""
    result = frequency_test(_bits_from_string(NIST_PI_BITS))
    assert result.statistic == pytest.approx(1.6)
    assert result.p_value == pytest.approx(0.109599, abs=1e-6)
    assert result.passed


def test_block_frequency_nist_example() -> None:
    """Пример NIST 2.2.8 (M = 10): χ² = 7.2, p-value = 0.706438."""
    result = block_frequency_test(_bits_from_string(NIST_PI_BITS), block_size=10)
    assert result.statistic == pytest.approx(7.2)
    assert result.p_value == pytest.approx(0.706438, abs=1e-6)


def test_runs_nist_example() -> None:
    """Пример NIST 2.3.8: p-value = 0.500798."""
    result = runs_test(_bits_from_string(NIST_PI_BITS))
    assert result.p_value == pytest.approx(0.500798, abs=1e-6)
    assert result.passed


def test_longest_run_known_classes() -> None:
    """16 блоков по 8 бит с частотами классов (4, 9, 3, 0), как в примере NIST 2.4.8.

    Теоретический ответ: χ² ≈ 4.8825, p-value ≈ 0.1806 (NIST приводит 0.180609).
    """
    blocks = ["01010101"] * 4 + ["11001010"] * 9 + ["11100101"] * 3
    result = longest_run_test(_bits_from_string("".join(blocks)))
    assert result.statistic == pytest.approx(4.882457, abs=1e-5)
    assert result.p_value == pytest.approx(0.180609, abs=1e-6)


# ---------------------------------------------------------------------------
# Случайные и дефектные последовательности
# ---------------------------------------------------------------------------

def test_urandom_passes_all_tests() -> None:
    """Последовательность из os.urandom проходит все семь тестов.

    Уровень значимости здесь намеренно очень мал (1e-6): при стандартных 0.01
    даже идеальный генератор проваливает хотя бы один из семи тестов в
    заметной доле запусков, и тест был бы нестабильным. Дефектные
    последовательности ниже дают p-value, практически равные нулю, и
    проваливаются при любом разумном пороге.
    """
    summary = run_all(_urandom_bits(100_000), alpha=1e-6)
    assert not summary.skipped
    assert len(summary.results) == 7
    assert summary.all_passed, summary.format_report()
    assert all(r.p_value is not None and 0.0 <= r.p_value <= 1.0 for r in summary.results)


def test_pvalues_are_calibrated_on_random_data() -> None:
    """Калибровка: на 200 случайных последовательностях доля провалов близка к alpha.

    Генератор детерминирован (фиксированный seed), поэтому тест воспроизводим.
    Допуск — правило трёх сигм из NIST: при alpha = 0.01 и 200 последовательностях
    допускается не более 6 провалов на тест.
    """
    rng = np.random.default_rng(12345)
    failures: dict[str, int] = {}
    for _ in range(200):
        summary = run_all(rng.integers(0, 2, 10_000, dtype=np.uint8), alpha=DEFAULT_ALPHA)
        assert not summary.skipped
        for result in summary.results:
            failures[result.name] = failures.get(result.name, 0) + (not result.passed)
    assert len(failures) == 7
    for name, count in failures.items():
        assert count <= 6, f"{name}: {count} провалов из 200"


def test_all_zeros_fails_everything() -> None:
    """Последовательность из одних нулей проваливает все семь тестов."""
    summary = run_all(np.zeros(10_000, dtype=np.uint8))
    assert len(summary.results) == 7
    assert summary.n_failed == 7
    assert not summary.all_passed


def test_alternating_fails_structural_tests() -> None:
    """Чередующаяся 0101… сбалансирована, но проваливает структурные тесты."""
    summary = run_all(np.tile(np.array([0, 1], dtype=np.uint8), 5_000))
    by_name = {r.name: r for r in summary.results}
    assert not summary.all_passed
    assert by_name["Frequency (Monobit)"].passed  # баланс идеальный: S = 0
    for name in ("Runs", "Longest Run of Ones", "Shannon Entropy", "Autocorrelation", "Chi-Square"):
        assert not by_name[name].passed, name


def test_runs_precondition_failure_is_reported() -> None:
    """Если нарушено предусловие NIST, тест не считается и p-value равно 0."""
    result = runs_test(np.zeros(1_000, dtype=np.uint8))
    assert result.p_value == 0.0
    assert not result.passed
    assert "Предусловие" in result.description


def test_entropy_statistic_range() -> None:
    """Энтропия на бит: у случайных данных близка к 1, у нулей равна 0."""
    random_result = shannon_entropy_test(_random_bits(100_000, seed=1))
    assert 0.99 < random_result.statistic <= 1.0
    assert shannon_entropy_test(np.zeros(10_000, dtype=np.uint8)).statistic == 0.0


# ---------------------------------------------------------------------------
# Автокорреляция
# ---------------------------------------------------------------------------

def test_autocorrelation_detects_period() -> None:
    """Периодическая последовательность с периодом 5 проваливает тест при lag = 5."""
    pattern = _random_bits(5, seed=3)
    bits = np.tile(pattern, 2_000)
    assert not autocorrelation_test(bits, lag=5).passed
    assert "lag = 5" in autocorrelation_test(bits, lag=5).description


@pytest.mark.parametrize("lag", [0, -1, 1.5, "1", True])
def test_autocorrelation_bad_lag(lag: object) -> None:
    """Некорректный lag — ValueError."""
    with pytest.raises(ValueError):
        autocorrelation_test(_random_bits(1_000, seed=1), lag=lag)  # type: ignore[arg-type]


def test_autocorrelation_lag_too_large() -> None:
    """Слишком большой lag — SequenceTooShortError."""
    with pytest.raises(SequenceTooShortError):
        autocorrelation_test(_random_bits(150, seed=1), lag=100)


def test_autocorrelation_profile_values() -> None:
    """Для 0101…: r(1) = −1, r(2) = +1."""
    profile = autocorrelation_profile(np.tile(np.array([0, 1], dtype=np.uint8), 500), max_lag=4)
    assert profile.shape == (4,)
    assert profile[0] == pytest.approx(-1.0)
    assert profile[1] == pytest.approx(1.0)


@pytest.mark.parametrize("max_lag", [0, -3, 2.5])
def test_autocorrelation_profile_bad_lag(max_lag: object) -> None:
    """Некорректный max_lag — ValueError."""
    with pytest.raises(ValueError):
        autocorrelation_profile(_random_bits(100, seed=1), max_lag=max_lag)  # type: ignore[arg-type]


def test_autocorrelation_profile_too_short() -> None:
    """Последовательность не длиннее max_lag + 1 — ValueError."""
    with pytest.raises(ValueError):
        autocorrelation_profile(_random_bits(10, seed=1), max_lag=9)


# ---------------------------------------------------------------------------
# Короткие последовательности
# ---------------------------------------------------------------------------

def test_run_all_marks_every_test_skipped_when_very_short() -> None:
    """При 50 битах ни один тест не применим, причины понятны."""
    summary = run_all(_random_bits(50, seed=1))
    assert summary.results == []
    assert len(summary.skipped) == 7
    assert not summary.all_passed
    assert all("слишком короткая" in item.reason for item in summary.skipped)
    assert all(item.min_length >= 100 for item in summary.skipped)
    assert "не применено 7" in summary.format_report()


def test_run_all_skips_only_inapplicable_tests() -> None:
    """При 100 битах не применимы только самая длинная серия и автокорреляция."""
    skipped = {item.name for item in run_all(_random_bits(100, seed=1)).skipped}
    assert skipped == {"Longest Run of Ones", "Autocorrelation"}


def test_run_all_127_and_128_bits() -> None:
    """Граница теста самой длинной серии: 127 — пропуск, 128 — выполнен."""
    assert [s.name for s in run_all(_random_bits(127, seed=1)).skipped] == ["Longest Run of Ones"]
    assert run_all(_random_bits(128, seed=1)).skipped == []


@pytest.mark.parametrize("test", ALL_TESTS)
def test_every_test_raises_too_short_error(test) -> None:  # type: ignore[no-untyped-def]
    """Каждый тест по отдельности сообщает о слишком короткой последовательности."""
    with pytest.raises(SequenceTooShortError) as info:
        test(_random_bits(20, seed=1))
    assert info.value.actual == 20
    assert info.value.required > 20
    assert isinstance(info.value, ValueError)
    assert info.value.test_name in str(info.value)


# ---------------------------------------------------------------------------
# Проверка параметров и входных данных
# ---------------------------------------------------------------------------

def test_rejects_non_array() -> None:
    """Список вместо массива — TypeError."""
    with pytest.raises(TypeError):
        frequency_test([0, 1] * 100)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.array([], dtype=np.uint8),
        np.array([0, 1, 2] * 50, dtype=np.uint8),
        np.array([0, 1, -1] * 50, dtype=np.int8),
        np.array([0.0, 1.0] * 100),
    ],
)
def test_rejects_bad_arrays(bad: np.ndarray) -> None:
    """Многомерные, пустые, не-0/1 и вещественные массивы — ValueError."""
    with pytest.raises(ValueError):
        run_all(bad)


def test_accepts_bool_and_int_dtypes() -> None:
    """Допустимы bool и целые типы со значениями 0/1."""
    base = _random_bits(1_000, seed=2)
    expected = frequency_test(base).p_value
    assert frequency_test(base.astype(bool)).p_value == expected
    assert frequency_test(base.astype(np.int64)).p_value == expected


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.5, "0.01", None, True])
def test_rejects_bad_alpha(alpha: object) -> None:
    """alpha вне (0, 1) или не число — ValueError."""
    with pytest.raises(ValueError):
        frequency_test(_random_bits(1_000, seed=1), alpha=alpha)  # type: ignore[arg-type]


def test_alpha_controls_verdict() -> None:
    """Один и тот же p-value даёт разный вердикт при разных alpha."""
    bits = _bits_from_string(NIST_PI_BITS)  # p ≈ 0.11
    assert frequency_test(bits, alpha=0.01).passed
    assert not frequency_test(bits, alpha=0.5).passed


def test_block_frequency_params() -> None:
    """Размер блока: некорректный — ValueError, больше последовательности — SequenceTooShortError."""
    bits = _random_bits(1_000, seed=1)
    with pytest.raises(ValueError):
        block_frequency_test(bits, block_size=1)
    with pytest.raises(SequenceTooShortError):
        block_frequency_test(bits, block_size=5_000)
    assert "M = 50" in block_frequency_test(bits, block_size=50).description


@pytest.mark.parametrize("symbol_bits", [0, 17, 2.5])
def test_symbol_bits_invalid(symbol_bits: object) -> None:
    """Длина символа вне 1..16 или не целая — ValueError."""
    for test in (shannon_entropy_test, chi_square_test):
        with pytest.raises(ValueError):
            test(_random_bits(10_000, seed=1), symbol_bits=symbol_bits)  # type: ignore[arg-type]


def test_symbol_bits_requires_enough_data() -> None:
    """8-битные символы на 1000 бит — недостаточно данных для χ²."""
    bits = _random_bits(1_000, seed=1)
    with pytest.raises(SequenceTooShortError):
        chi_square_test(bits, symbol_bits=8)
    assert chi_square_test(bits, symbol_bits=3).passed


def test_run_all_passes_custom_parameters() -> None:
    """Параметры run_all доходят до тестов."""
    summary = run_all(_random_bits(5_000, seed=4), block_size=50, symbol_bits=3, autocorr_lag=7)
    descriptions = {r.name: r.description for r in summary.results}
    assert "M = 50" in descriptions["Block Frequency"]
    assert "3-битным" in descriptions["Shannon Entropy"]
    assert "lag = 7" in descriptions["Autocorrelation"]


# ---------------------------------------------------------------------------
# Сводка и отчёт
# ---------------------------------------------------------------------------

def test_summary_counts_and_report() -> None:
    """Счётчики сводки согласованы, отчёт содержит названия тестов."""
    summary = run_all(_random_bits(10_000, seed=5))
    assert isinstance(summary, AnalysisSummary)
    assert summary.n_bits == 10_000
    assert summary.alpha == DEFAULT_ALPHA
    assert summary.n_passed + summary.n_failed == len(summary.results) == 7
    report = summary.format_report()
    for result in summary.results:
        assert isinstance(result, TestResult)
        assert result.name in report
        assert result.description
    assert "Итого" in report


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------

def test_plot_results_creates_three_panels_and_file(tmp_path: Path) -> None:
    """Рисунок содержит три графика и сохраняется в файл."""
    bits = _random_bits(20_000, seed=6)
    target = tmp_path / "report.png"
    figure = plot_results(bits, run_all(bits), save_path=target)
    assert isinstance(figure, Figure)
    assert len(figure.axes) == 3
    assert target.exists() and target.stat().st_size > 0


def test_plot_results_handles_short_sequences() -> None:
    """Для очень короткой последовательности график строится без ошибок."""
    bits = np.zeros(60, dtype=np.uint8)
    figure = plot_results(bits, run_all(bits), max_lag=100)
    assert len(figure.axes) == 3


def test_plot_results_rejects_bad_input() -> None:
    """Слишком короткий или некорректный вход — ошибка с понятным типом."""
    bits = _random_bits(200, seed=1)
    summary = run_all(bits)
    with pytest.raises(ValueError):
        plot_results(np.array([0, 1], dtype=np.uint8), summary)
    with pytest.raises(ValueError):
        plot_results(bits, summary, max_lag=0)
    with pytest.raises(TypeError):
        plot_results([0, 1, 0, 1], summary)  # type: ignore[arg-type]