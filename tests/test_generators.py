"""Тесты единого интерфейса генераторов."""

from __future__ import annotations

import numpy as np
import pytest

from core.base import KeyGenerator
from core.neural_generator import NeuralGenerator
from core.standard_generator import StandardGenerator


def test_keygenerator_is_abstract() -> None:
    """Абстрактный класс нельзя инстанцировать."""
    with pytest.raises(TypeError):
        KeyGenerator()  # type: ignore[abstract]


@pytest.mark.parametrize("n_bits", [1, 8, 13, 256, 1000])
def test_standard_generator_output(n_bits: int) -> None:
    """Эталонный генератор возвращает корректный массив 0/1."""
    bits = StandardGenerator().generate_bits(n_bits)
    assert bits.dtype == np.uint8
    assert bits.shape == (n_bits,)
    assert set(np.unique(bits)).issubset({0, 1})


@pytest.mark.parametrize("bad", [0, -5, 3.5, "8", True])
def test_standard_generator_rejects_bad_n_bits(bad: object) -> None:
    """Некорректный n_bits — ValueError."""
    with pytest.raises(ValueError):
        StandardGenerator().generate_bits(bad)  # type: ignore[arg-type]


def test_generators_have_names() -> None:
    """У каждого генератора непустое имя."""
    for gen in (StandardGenerator(), NeuralGenerator()):
        assert isinstance(gen.name, str) and gen.name


def test_generators_share_interface() -> None:
    """Оба генератора реализуют единый интерфейс KeyGenerator."""
    assert isinstance(StandardGenerator(), KeyGenerator)
    assert isinstance(NeuralGenerator(), KeyGenerator)