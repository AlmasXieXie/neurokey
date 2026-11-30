"""Базовый интерфейс генераторов ключевого материала."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class KeyGenerator(ABC):
    """Абстрактный генератор ключевого материала.

    Все генераторы (эталонный CSPRNG и нейросетевой) реализуют единый
    интерфейс, чтобы их можно было сравнивать в analyzer и benchmark.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Человекочитаемое имя генератора (для отчётов и графиков)."""

    @abstractmethod
    def generate_bits(self, n_bits: int) -> np.ndarray:
        """Сгенерировать последовательность бит.

        Args:
            n_bits: Количество бит (положительное целое).

        Returns:
            Одномерный массив numpy длиной ``n_bits``, dtype ``uint8``,
            значения только 0 или 1.

        Raises:
            ValueError: Если ``n_bits`` не является положительным целым.
        """

    @staticmethod
    def _check_n_bits(n_bits: int) -> None:
        """Проверить корректность запрошенного количества бит.

        Args:
            n_bits: Проверяемое значение.

        Raises:
            ValueError: Если значение не является положительным целым.
        """
        if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)):
            raise ValueError(f"n_bits должно быть целым числом, получено: {type(n_bits).__name__}")
        if n_bits <= 0:
            raise ValueError(f"n_bits должно быть положительным, получено: {n_bits}")