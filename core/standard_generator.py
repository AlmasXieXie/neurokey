"""Эталонный генератор на основе CSPRNG операционной системы."""

from __future__ import annotations

import secrets

import numpy as np

from core.base import KeyGenerator

STANDARD_KEY_BITS: tuple[int, ...] = (128, 256, 512, 1024)
"""Типовые длины ключевого материала (для интерфейса, бенчмарка и тестов)."""


class StandardGenerator(KeyGenerator):
    """Эталонный криптостойкий генератор (``secrets`` / ``os.urandom``).

    Поддерживает типовые длины из ``STANDARD_KEY_BITS`` (128, 256, 512, 1024 бит)
    и любую другую положительную длину. Источником случайности служит CSPRNG
    операционной системы: ``secrets.token_bytes`` использует ``os.urandom``.
    """

    @property
    def name(self) -> str:
        """Имя генератора."""
        return "CSPRNG (secrets)"

    def generate_bits(self, n_bits: int) -> np.ndarray:
        """Сгенерировать ``n_bits`` случайных бит из CSPRNG ОС.

        Если ``n_bits`` не кратно 8, лишние биты последнего байта отбрасываются;
        на равномерность оставшихся бит это не влияет.

        Args:
            n_bits: Количество бит (положительное целое, любая длина).

        Returns:
            Одномерный массив uint8 со значениями 0/1 длиной ``n_bits``.

        Raises:
            ValueError: Если ``n_bits`` не является положительным целым.
        """
        self._check_n_bits(n_bits)
        count = int(n_bits)
        n_bytes = (count + 7) // 8
        raw = np.frombuffer(secrets.token_bytes(n_bytes), dtype=np.uint8)
        return np.unpackbits(raw, count=count)