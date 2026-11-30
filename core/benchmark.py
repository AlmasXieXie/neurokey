"""Сравнение генераторов ключевого материала."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.analyzer import TestResult
from core.base import KeyGenerator


@dataclass
class BenchmarkResult:
    """Результат замера одного генератора.

    Attributes:
        generator_name: Имя генератора.
        n_bits: Длина последовательности в битах.
        mean_time_s: Среднее время генерации, секунды.
        tests: Результаты статистических тестов.
    """

    generator_name: str
    n_bits: int
    mean_time_s: float
    tests: list[TestResult] = field(default_factory=list)


def run_benchmark(
    generators: list[KeyGenerator],
    n_bits: int = 1_000_000,
    repeats: int = 5,
    alpha: float = 0.01,
) -> list[BenchmarkResult]:
    """Сравнить генераторы по скорости и результатам статистических тестов.

    Args:
        generators: Список генераторов для сравнения.
        n_bits: Длина последовательности в битах.
        repeats: Число повторов замера времени.
        alpha: Уровень значимости тестов.

    Returns:
        Список результатов, по одному на генератор.

    Raises:
        ValueError: Если параметры некорректны.
        NotImplementedError: Пока функция не реализована.
    """
    raise NotImplementedError