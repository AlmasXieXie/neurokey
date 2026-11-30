"""Управление ключами: генерация, форматы вывода, экспорт и вывод AES-ключа."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from core.base import KeyGenerator
from core.standard_generator import StandardGenerator

OutputFormat = Literal["binary", "hex"]
"""Поддерживаемые форматы текстового вывода ключа."""

GeneratorKind = Literal["standard", "neural"]
"""Поддерживаемые виды генераторов."""

AES_KEY_LENGTHS_BYTES: tuple[int, ...] = (16, 32)
"""Допустимые длины AES-ключа в байтах (AES-128 и AES-256)."""

MIN_KEY_MATERIAL_BYTES: int = 16
"""Минимальная длина ключевого материала для HKDF: 128 бит."""

MAX_KEY_MATERIAL_BYTES: int = 128
"""Максимальная длина ключевого материала для HKDF: 1024 бит."""

DEFAULT_HKDF_INFO: bytes = b"neurokey"
"""Контекстная строка HKDF по умолчанию."""

KEY_FILE_SUFFIX: str = ".key"
"""Обязательное расширение файла ключа."""


class KeyManagerError(Exception):
    """Ошибка управления ключами (некорректный вывод генератора, сбой записи файла)."""


# ---------------------------------------------------------------------------
# Преобразования между битами, байтами и строками
# ---------------------------------------------------------------------------

def _validate_bits(bits: np.ndarray) -> None:
    """Проверить, что ``bits`` — одномерный массив из нулей и единиц.

    Raises:
        TypeError: Если передан не numpy.ndarray.
        ValueError: Если массив не одномерный, пустой или содержит не 0/1.
    """
    if not isinstance(bits, np.ndarray):
        raise TypeError(f"Ожидался numpy.ndarray, получено: {type(bits).__name__}")
    if bits.ndim != 1:
        raise ValueError(f"Ожидался одномерный массив, получена размерность: {bits.ndim}")
    if bits.size == 0:
        raise ValueError("Пустая последовательность бит")
    if not np.isin(bits, (0, 1)).all():
        raise ValueError("Массив должен содержать только значения 0 и 1")


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Преобразовать массив бит в байты (старший бит первым).

    Args:
        bits: Одномерный массив 0/1, длина кратна 8.

    Returns:
        Байтовая строка длиной ``len(bits) // 8``.

    Raises:
        TypeError: Если передан не numpy.ndarray.
        ValueError: Если массив некорректен или его длина не кратна 8.
    """
    _validate_bits(bits)
    if bits.size % 8 != 0:
        raise ValueError(f"Длина должна быть кратна 8, получено: {bits.size}")
    return np.packbits(bits.astype(np.uint8)).tobytes()


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Преобразовать байты в массив бит (старший бит первым).

    Args:
        data: Непустая байтовая строка.

    Returns:
        Массив uint8 со значениями 0/1 длиной ``len(data) * 8``.

    Raises:
        TypeError: Если ``data`` не bytes/bytearray.
        ValueError: Если ``data`` пустая.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"Ожидались bytes, получено: {type(data).__name__}")
    if len(data) == 0:
        raise ValueError("Пустая байтовая строка")
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bits_to_hex(bits: np.ndarray) -> str:
    """Преобразовать массив бит в hex-строку.

    Args:
        bits: Одномерный массив 0/1, длина кратна 8.

    Returns:
        Строка в нижнем регистре, например ``"a3f0"``.

    Raises:
        TypeError: Если передан не numpy.ndarray.
        ValueError: Если массив некорректен или его длина не кратна 8.
    """
    return bits_to_bytes(bits).hex()


def bits_to_binary_string(bits: np.ndarray) -> str:
    """Преобразовать массив бит в строку из символов '0' и '1'.

    Args:
        bits: Одномерный массив 0/1 (кратность 8 не требуется).

    Returns:
        Строка вида ``"01101001"``.

    Raises:
        TypeError: Если передан не numpy.ndarray.
        ValueError: Если массив некорректен.
    """
    _validate_bits(bits)
    return "".join(map(str, bits.astype(np.uint8).tolist()))


# ---------------------------------------------------------------------------
# Генерация ключа
# ---------------------------------------------------------------------------

def create_generator(kind: str) -> KeyGenerator:
    """Создать генератор по его виду.

    Args:
        kind: ``"standard"`` (CSPRNG) или ``"neural"`` (нейросеть); регистр не важен.

    Returns:
        Экземпляр генератора.

    Raises:
        TypeError: Если ``kind`` не строка.
        ValueError: Если вид генератора неизвестен.
    """
    if not isinstance(kind, str):
        raise TypeError(f"Вид генератора должен быть строкой, получено: {type(kind).__name__}")
    normalized = kind.strip().lower()
    if normalized == "standard":
        return StandardGenerator()
    if normalized == "neural":
        # Отложенный импорт: нейросетевой модуль (PyTorch) тяжёлый, а эталонному
        # генератору он не нужен.
        from core.neural_generator import NeuralGenerator

        return NeuralGenerator()
    raise ValueError(f"Неизвестный генератор: {kind!r}. Допустимо: 'standard', 'neural'")


def generate_key(generator: KeyGenerator | str, n_bits: int) -> np.ndarray:
    """Сгенерировать ключевой материал выбранным генератором.

    Вывод генератора проверяется: нейросетевой источник исследуется,
    поэтому его результат нельзя принимать на веру.

    Args:
        generator: Экземпляр ``KeyGenerator`` или вид генератора
            (``"standard"`` / ``"neural"``).
        n_bits: Длина ключа в битах (положительная, кратная 8).

    Returns:
        Одномерный массив uint8 со значениями 0/1 длиной ``n_bits``.

    Raises:
        TypeError: Если ``generator`` имеет неподходящий тип.
        ValueError: Если ``n_bits`` некорректно или вид генератора неизвестен.
        KeyManagerError: Если генератор вернул данные неверной длины, типа
            или со значениями не из {0, 1}.
        NotImplementedError: Если выбранный генератор ещё не реализован.
    """
    if isinstance(n_bits, bool) or not isinstance(n_bits, int):
        raise ValueError(f"n_bits должно быть целым числом, получено: {type(n_bits).__name__}")
    if n_bits <= 0 or n_bits % 8 != 0:
        raise ValueError(f"n_bits должно быть положительным и кратным 8, получено: {n_bits}")

    gen = create_generator(generator) if isinstance(generator, str) else generator
    if not isinstance(gen, KeyGenerator):
        raise TypeError(f"Ожидался KeyGenerator или строка, получено: {type(gen).__name__}")

    bits = gen.generate_bits(n_bits)

    try:
        _validate_bits(bits)
    except (TypeError, ValueError) as exc:
        raise KeyManagerError(f"Генератор «{gen.name}» вернул некорректные данные: {exc}") from exc
    if bits.dtype != np.uint8:
        raise KeyManagerError(f"Генератор «{gen.name}» вернул dtype {bits.dtype}, ожидался uint8")
    if bits.size != n_bits:
        raise KeyManagerError(
            f"Генератор «{gen.name}» вернул {bits.size} бит вместо запрошенных {n_bits}"
        )
    return bits


# ---------------------------------------------------------------------------
# Форматы вывода и экспорт
# ---------------------------------------------------------------------------

def format_key(bits: np.ndarray, fmt: OutputFormat = "hex") -> str:
    """Представить ключ строкой в выбранном формате.

    Args:
        bits: Массив бит ключа.
        fmt: ``"hex"`` (длина должна быть кратна 8) или ``"binary"``.

    Returns:
        Строковое представление ключа.

    Raises:
        ValueError: Если формат неизвестен или массив некорректен.
        TypeError: Если ``bits`` не numpy.ndarray.
    """
    if fmt == "hex":
        return bits_to_hex(bits)
    if fmt == "binary":
        return bits_to_binary_string(bits)
    raise ValueError(f"Неизвестный формат: {fmt!r}. Допустимо: 'binary', 'hex'")


def _write_new_file(path: Path, data: bytes, overwrite: bool) -> None:
    """Записать байты в файл с правами владельца (0o600 на POSIX).

    Args:
        path: Путь к файлу.
        data: Записываемые данные.
        overwrite: Разрешить перезапись существующего файла.

    Raises:
        KeyManagerError: Если файл существует (и ``overwrite=False``) или запись не удалась.
    """
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if overwrite else os.O_EXCL)
    flags |= getattr(os, "O_BINARY", 0)  # Windows: без трансляции переводов строк
    try:
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "wb") as file:
            file.write(data)
    except FileExistsError as exc:
        raise KeyManagerError(
            f"Файл уже существует: {path} (укажите overwrite=True для перезаписи)"
        ) from exc
    except OSError as exc:
        raise KeyManagerError(f"Не удалось записать файл {path}: {exc}") from exc


def export_key_txt(
    bits: np.ndarray,
    path: str | Path,
    fmt: OutputFormat = "hex",
    overwrite: bool = False,
) -> Path:
    """Экспортировать ключ в текстовый файл (одна строка).

    Args:
        bits: Массив бит ключа.
        path: Путь к файлу (например, ``key.txt``).
        fmt: Формат записи: ``"hex"`` или ``"binary"``.
        overwrite: Разрешить перезапись существующего файла.

    Returns:
        Путь к созданному файлу.

    Raises:
        ValueError: Если формат неизвестен или массив бит некорректен.
        TypeError: Если ``bits`` не numpy.ndarray.
        KeyManagerError: Если файл существует (и ``overwrite=False``) или запись не удалась.
    """
    text = format_key(bits, fmt) + "\n"
    target = Path(path)
    _write_new_file(target, text.encode("ascii"), overwrite)
    return target


def export_key_file(bits: np.ndarray, path: str | Path, overwrite: bool = False) -> Path:
    """Экспортировать ключ в бинарный файл ключа (``.key``).

    В файл записываются «сырые» байты ключа без заголовков и переводов строк.

    Args:
        bits: Массив бит ключа (длина кратна 8).
        path: Путь к файлу; расширение должно быть ``.key``.
        overwrite: Разрешить перезапись существующего файла.

    Returns:
        Путь к созданному файлу.

    Raises:
        ValueError: Если расширение не ``.key`` или массив бит некорректен.
        TypeError: Если ``bits`` не numpy.ndarray.
        KeyManagerError: Если файл существует (и ``overwrite=False``) или запись не удалась.
    """
    target = Path(path)
    if target.suffix.lower() != KEY_FILE_SUFFIX:
        raise ValueError(f"Файл ключа должен иметь расширение {KEY_FILE_SUFFIX}, получено: {target.name}")
    _write_new_file(target, bits_to_bytes(bits), overwrite)
    return target


# ---------------------------------------------------------------------------
# Вывод AES-ключа
# ---------------------------------------------------------------------------

# Почему ключ 512/1024 бит не подставляется в AES напрямую.
#
# 1. AES принимает ключи строго фиксированной длины (128/192/256 бит). Ключевой
#    материал в 512 или 1024 бит либо будет отвергнут, либо его придётся молча
#    обрезать, выбросив большую часть материала без какого-либо обоснования.
# 2. Выход нейросетевого генератора — исследуемый источник: он может иметь
#    смещение и корреляции. HKDF (шаг extract) «собирает» из такого материала
#    равномерный псевдослучайный ключ, а прямая подстановка отдала бы AES
#    сырой вывод генератора как есть.
# 3. Параметры salt и info дают разделение контекстов: из одного материала
#    можно вывести независимые ключи для разных целей (текст, файлы и т.д.),
#    не используя один и тот же ключ повторно.
# 4. Так не возникает зависимости криптосхемы от длины и формата выхода
#    конкретного генератора: AES-GCM всегда получает ключ правильной длины.

def derive_aes_key(
    key_material: bytes,
    length: int = 32,
    salt: bytes | None = None,
    info: bytes = DEFAULT_HKDF_INFO,
) -> bytes:
    """Вывести AES-ключ из ключевого материала через HKDF-SHA256.

    Работает для ключевого материала длиной 128–1024 бит (16–128 байт)
    и выдаёт ключ в 16 байт (AES-128) или 32 байта (AES-256).

    Соль не секретна: если она используется, её нужно сохранить вместе
    с шифртекстом. При ``salt=None`` HKDF использует строку нулей (RFC 5869).

    Args:
        key_material: Исходный ключевой материал (от любого генератора).
        length: Длина выходного ключа в байтах: 16 или 32.
        salt: Необязательная соль HKDF.
        info: Контекстная строка HKDF (разделение областей применения ключа).

    Returns:
        Ключ длиной ``length`` байт.

    Raises:
        TypeError: Если ``key_material``, ``salt`` или ``info`` имеют неверный тип.
        ValueError: Если ``length`` не 16/32 или длина материала вне 16–128 байт.
    """
    if not isinstance(key_material, (bytes, bytearray)):
        raise TypeError(f"key_material должен быть bytes, получено: {type(key_material).__name__}")
    if salt is not None and not isinstance(salt, (bytes, bytearray)):
        raise TypeError(f"salt должна быть bytes или None, получено: {type(salt).__name__}")
    if not isinstance(info, (bytes, bytearray)):
        raise TypeError(f"info должна быть bytes, получено: {type(info).__name__}")
    if length not in AES_KEY_LENGTHS_BYTES:
        raise ValueError(f"length должна быть 16 или 32 байта, получено: {length!r}")
    if not MIN_KEY_MATERIAL_BYTES <= len(key_material) <= MAX_KEY_MATERIAL_BYTES:
        raise ValueError(
            f"Длина ключевого материала должна быть от {MIN_KEY_MATERIAL_BYTES * 8} "
            f"до {MAX_KEY_MATERIAL_BYTES * 8} бит, получено: {len(key_material) * 8}"
        )

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=None if salt is None else bytes(salt),
        info=bytes(info),
    )
    return hkdf.derive(bytes(key_material))