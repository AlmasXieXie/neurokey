"""Тесты key_manager: форматы, генерация, экспорт и derive_aes_key."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from core.base import KeyGenerator
from core.key_manager import (
    KeyManagerError,
    bits_to_binary_string,
    bits_to_bytes,
    bits_to_hex,
    bytes_to_bits,
    create_generator,
    derive_aes_key,
    export_key_file,
    export_key_txt,
    format_key,
    generate_key,
)
from core.standard_generator import STANDARD_KEY_BITS, StandardGenerator


# ---------------------------------------------------------------------------
# Вспомогательные генераторы для проверки защиты от некорректного вывода
# ---------------------------------------------------------------------------

class _WrongLengthGenerator(KeyGenerator):
    """Возвращает больше бит, чем запрошено."""

    @property
    def name(self) -> str:
        return "wrong-length"

    def generate_bits(self, n_bits: int) -> np.ndarray:
        return np.zeros(n_bits + 8, dtype=np.uint8)


class _NonBinaryGenerator(KeyGenerator):
    """Возвращает значения вне {0, 1}."""

    @property
    def name(self) -> str:
        return "non-binary"

    def generate_bits(self, n_bits: int) -> np.ndarray:
        return np.full(n_bits, 2, dtype=np.uint8)


class _WrongDtypeGenerator(KeyGenerator):
    """Возвращает dtype, отличный от uint8."""

    @property
    def name(self) -> str:
        return "wrong-dtype"

    def generate_bits(self, n_bits: int) -> np.ndarray:
        return np.zeros(n_bits, dtype=np.int64)


# ---------------------------------------------------------------------------
# Преобразования бит/байт/строк
# ---------------------------------------------------------------------------

def test_bits_to_bytes_known_value() -> None:
    """Известное значение: 10100101 -> 0xA5."""
    bits = np.array([1, 0, 1, 0, 0, 1, 0, 1], dtype=np.uint8)
    assert bits_to_bytes(bits) == b"\xa5"


def test_roundtrip_bytes_bits() -> None:
    """bytes -> bits -> bytes возвращает исходные данные."""
    data = bytes(range(32))
    assert bits_to_bytes(bytes_to_bits(data)) == data


def test_bits_to_hex() -> None:
    """Hex-представление совпадает с ожидаемым."""
    assert bits_to_hex(bytes_to_bits(b"\x0f\xa3")) == "0fa3"


def test_bits_to_binary_string() -> None:
    """Двоичная строка совпадает с ожидаемой."""
    bits = np.array([0, 1, 1, 0, 1], dtype=np.uint8)
    assert bits_to_binary_string(bits) == "01101"


def test_length_not_multiple_of_8_raises() -> None:
    """Длина не кратна 8 — ValueError."""
    with pytest.raises(ValueError):
        bits_to_bytes(np.array([1, 0, 1], dtype=np.uint8))


def test_non_binary_values_raise() -> None:
    """Значения вне {0, 1} — ValueError."""
    with pytest.raises(ValueError):
        bits_to_bytes(np.array([0, 1, 2, 0, 1, 0, 1, 0], dtype=np.uint8))


def test_wrong_types_raise() -> None:
    """Некорректные типы — TypeError."""
    with pytest.raises(TypeError):
        bits_to_hex([1, 0, 1, 0, 1, 0, 1, 0])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bytes_to_bits("abc")  # type: ignore[arg-type]


def test_empty_inputs_raise() -> None:
    """Пустые входы — ValueError."""
    with pytest.raises(ValueError):
        bytes_to_bits(b"")
    with pytest.raises(ValueError):
        bits_to_bytes(np.array([], dtype=np.uint8))


# ---------------------------------------------------------------------------
# Создание генераторов и генерация ключа
# ---------------------------------------------------------------------------

def test_create_generator_standard() -> None:
    """Вид 'standard' даёт StandardGenerator (регистр и пробелы не важны)."""
    assert isinstance(create_generator("standard"), StandardGenerator)
    assert isinstance(create_generator("  Standard "), StandardGenerator)


def test_create_generator_unknown() -> None:
    """Неизвестный вид — ValueError, не строка — TypeError."""
    with pytest.raises(ValueError):
        create_generator("quantum")
    with pytest.raises(TypeError):
        create_generator(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_bits", STANDARD_KEY_BITS)
def test_generate_key_lengths(n_bits: int) -> None:
    """Ключи типовых длин генерируются корректно (по имени и по экземпляру)."""
    for source in ("standard", StandardGenerator()):
        bits = generate_key(source, n_bits)
        assert bits.shape == (n_bits,)
        assert bits.dtype == np.uint8
        assert set(np.unique(bits)).issubset({0, 1})


@pytest.mark.parametrize("bad", [0, -8, 13, 100, 2.5, "128", True])
def test_generate_key_bad_length(bad: object) -> None:
    """Длина должна быть положительной, целой и кратной 8."""
    with pytest.raises(ValueError):
        generate_key("standard", bad)  # type: ignore[arg-type]


def test_generate_key_bad_generator_type() -> None:
    """Объект неподходящего типа — TypeError."""
    with pytest.raises(TypeError):
        generate_key(object(), 128)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "generator",
    [_WrongLengthGenerator(), _NonBinaryGenerator(), _WrongDtypeGenerator()],
)
def test_generate_key_rejects_bad_generator_output(generator: KeyGenerator) -> None:
    """Некорректный вывод генератора — KeyManagerError."""
    with pytest.raises(KeyManagerError):
        generate_key(generator, 128)


# ---------------------------------------------------------------------------
# Форматы вывода
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_bits", STANDARD_KEY_BITS)
def test_format_key_lengths(n_bits: int) -> None:
    """Длины строк: binary — n_bits символов, hex — n_bits / 4 символов."""
    bits = generate_key("standard", n_bits)
    binary = format_key(bits, "binary")
    hex_str = format_key(bits, "hex")
    assert len(binary) == n_bits
    assert set(binary) <= {"0", "1"}
    assert len(hex_str) == n_bits // 4
    assert int(hex_str, 16) == int(binary, 2)


def test_format_key_hex_roundtrip() -> None:
    """hex -> bytes -> bits возвращает исходный ключ."""
    bits = generate_key("standard", 256)
    restored = bytes_to_bits(bytes.fromhex(format_key(bits, "hex")))
    assert np.array_equal(bits, restored)


def test_format_key_unknown_format() -> None:
    """Неизвестный формат — ValueError."""
    bits = generate_key("standard", 128)
    with pytest.raises(ValueError):
        format_key(bits, "base64")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Экспорт
# ---------------------------------------------------------------------------

def test_export_txt_hex(tmp_path: Path) -> None:
    """TXT в hex содержит ключ одной строкой."""
    bits = generate_key("standard", 256)
    path = export_key_txt(bits, tmp_path / "key.txt", fmt="hex")
    assert path.read_text(encoding="ascii") == bits_to_hex(bits) + "\n"


def test_export_txt_binary(tmp_path: Path) -> None:
    """TXT в binary содержит строку из 0 и 1."""
    bits = generate_key("standard", 128)
    path = export_key_txt(bits, tmp_path / "key_bin.txt", fmt="binary")
    assert path.read_text(encoding="ascii") == bits_to_binary_string(bits) + "\n"


@pytest.mark.parametrize("n_bits", STANDARD_KEY_BITS)
def test_export_key_file_raw_bytes(tmp_path: Path, n_bits: int) -> None:
    """Файл .key содержит ровно сырые байты ключа."""
    bits = generate_key("standard", n_bits)
    path = export_key_file(bits, tmp_path / "secret.key")
    assert path.read_bytes() == bits_to_bytes(bits)
    assert path.stat().st_size == n_bits // 8


def test_export_key_file_requires_key_suffix(tmp_path: Path) -> None:
    """Расширение, отличное от .key, — ValueError, файл не создаётся."""
    bits = generate_key("standard", 128)
    target = tmp_path / "secret.bin"
    with pytest.raises(ValueError):
        export_key_file(bits, target)
    assert not target.exists()


def test_export_refuses_overwrite_by_default(tmp_path: Path) -> None:
    """Существующий файл не перезаписывается без overwrite=True."""
    first = generate_key("standard", 128)
    second = generate_key("standard", 128)
    target = tmp_path / "k.key"
    export_key_file(first, target)
    with pytest.raises(KeyManagerError):
        export_key_file(second, target)
    assert target.read_bytes() == bits_to_bytes(first)
    export_key_file(second, target, overwrite=True)
    assert target.read_bytes() == bits_to_bytes(second)


def test_export_missing_directory(tmp_path: Path) -> None:
    """Отсутствующая папка назначения — KeyManagerError."""
    bits = generate_key("standard", 128)
    with pytest.raises(KeyManagerError):
        export_key_txt(bits, tmp_path / "no_such_dir" / "key.txt")


# ---------------------------------------------------------------------------
# derive_aes_key
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("material_bits", [128, 256, 512, 1024])
@pytest.mark.parametrize("length", [16, 32])
def test_derive_lengths(material_bits: int, length: int) -> None:
    """Для материала 128–1024 бит выдаётся ключ ровно 16 или 32 байта."""
    key = derive_aes_key(os.urandom(material_bits // 8), length=length)
    assert isinstance(key, bytes)
    assert len(key) == length


def test_derive_default_length_is_32() -> None:
    """По умолчанию выдаётся AES-256 ключ."""
    assert len(derive_aes_key(os.urandom(32))) == 32


def test_derive_is_deterministic() -> None:
    """Одинаковые входные данные дают одинаковый ключ."""
    material = os.urandom(64)
    assert derive_aes_key(material, 32, b"salt") == derive_aes_key(material, 32, b"salt")


def test_derive_depends_on_salt_info_and_material() -> None:
    """Смена соли, info или материала меняет ключ."""
    material = os.urandom(32)
    base = derive_aes_key(material, 32, salt=b"salt-1", info=b"ctx-1")
    assert derive_aes_key(material, 32, salt=b"salt-2", info=b"ctx-1") != base
    assert derive_aes_key(material, 32, salt=b"salt-1", info=b"ctx-2") != base
    changed = bytes([material[0] ^ 1]) + material[1:]
    assert derive_aes_key(changed, 32, salt=b"salt-1", info=b"ctx-1") != base


def test_derive_rfc5869_vector() -> None:
    """Известный ответ: тестовый вектор A.1 из RFC 5869 (HKDF-SHA256).

    В RFC длина выхода 42 байта; первые 16/32 байт выхода HKDF не зависят
    от запрошенной длины, поэтому сверяем префиксы.
    """
    ikm = bytes.fromhex("0b" * 22)
    salt = bytes.fromhex("000102030405060708090a0b0c")
    info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
    expected = "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
    assert derive_aes_key(ikm, 32, salt, info).hex() == expected
    assert derive_aes_key(ikm, 16, salt, info).hex() == expected[:32]


@pytest.mark.parametrize("bad_length", [0, 8, 24, 64, -16, "32"])
def test_derive_invalid_length(bad_length: object) -> None:
    """Допустимы только 16 и 32 байта."""
    with pytest.raises(ValueError):
        derive_aes_key(os.urandom(32), length=bad_length)  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [0, 8, 15, 129, 256])
def test_derive_invalid_material_size(size: int) -> None:
    """Материал короче 128 бит или длиннее 1024 бит отвергается."""
    with pytest.raises(ValueError):
        derive_aes_key(os.urandom(size))


def test_derive_invalid_types() -> None:
    """Некорректные типы аргументов — TypeError."""
    with pytest.raises(TypeError):
        derive_aes_key("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        derive_aes_key(os.urandom(32), salt="salt")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        derive_aes_key(os.urandom(32), info="info")  # type: ignore[arg-type]


@pytest.mark.parametrize("n_bits", STANDARD_KEY_BITS)
def test_pipeline_generate_to_aes_key(n_bits: int) -> None:
    """Сквозной сценарий: генерация -> байты -> HKDF -> AES-ключ."""
    material = bits_to_bytes(generate_key("standard", n_bits))
    assert len(derive_aes_key(material, 16)) == 16
    assert len(derive_aes_key(material, 32)) == 32