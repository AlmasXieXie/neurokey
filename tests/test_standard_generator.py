"""Тесты эталонного генератора StandardGenerator."""

from __future__ import annotations

import numpy as np
import pytest

from core.standard_generator import STANDARD_KEY_BITS, StandardGenerator


def test_standard_lengths_constant() -> None:
    """Типовые длины соответствуют ТЗ."""
    assert STANDARD_KEY_BITS == (128, 256, 512, 1024)


@pytest.mark.parametrize("n_bits", STANDARD_KEY_BITS)
def test_standard_lengths(n_bits: int) -> None:
    """Для типовых длин возвращается массив uint8 из 0/1 нужной длины."""
    bits = StandardGenerator().generate_bits(n_bits)
    assert bits.dtype == np.uint8
    assert bits.shape == (n_bits,)
    assert set(np.unique(bits)).issubset({0, 1})


@pytest.mark.parametrize("n_bits", [1, 7, 9, 100, 333, 1500])
def test_arbitrary_lengths(n_bits: int) -> None:
    """Произвольные длины (в том числе не кратные 8) поддерживаются."""
    bits = StandardGenerator().generate_bits(n_bits)
    assert bits.shape == (n_bits,)
    assert bits.dtype == np.uint8
    assert set(np.unique(bits)).issubset({0, 1})


@pytest.mark.parametrize("bad", [0, -1, 2.5, "128", None, True])
def test_invalid_n_bits(bad: object) -> None:
    """Некорректная длина — ValueError."""
    with pytest.raises(ValueError):
        StandardGenerator().generate_bits(bad)  # type: ignore[arg-type]


def test_outputs_differ() -> None:
    """Два вызова дают разные последовательности (коллизия 256 бит невероятна)."""
    gen = StandardGenerator()
    assert not np.array_equal(gen.generate_bits(256), gen.generate_bits(256))


def test_rough_balance() -> None:
    """Доля единиц близка к 0.5 (допуск ~6 сигма, ложное срабатывание практически исключено)."""
    bits = StandardGenerator().generate_bits(100_000)
    assert abs(float(bits.mean()) - 0.5) < 0.01


def test_name() -> None:
    """Имя генератора — непустая строка."""
    assert StandardGenerator().name