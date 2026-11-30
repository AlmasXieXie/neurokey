"""Шифрование текста и файлов стандартным AES-GCM."""

from __future__ import annotations

from pathlib import Path


class CryptoError(Exception):
    """Ошибка шифрования или расшифрования (в том числе неверный ключ/тег)."""


def encrypt_text(plaintext: str, key: bytes, aad: bytes | None = None) -> bytes:
    """Зашифровать текст AES-GCM.

    Args:
        plaintext: Исходный текст (UTF-8).
        key: AES-ключ 16 или 32 байта.
        aad: Дополнительные аутентифицируемые данные.

    Returns:
        Контейнер: nonce + шифртекст + тег.

    Raises:
        CryptoError: При некорректном ключе или сбое шифрования.
        NotImplementedError: Пока функция не реализована.
    """
    raise NotImplementedError


def decrypt_text(container: bytes, key: bytes, aad: bytes | None = None) -> str:
    """Расшифровать текст, зашифрованный ``encrypt_text``.

    Args:
        container: Контейнер: nonce + шифртекст + тег.
        key: AES-ключ 16 или 32 байта.
        aad: Дополнительные аутентифицируемые данные.

    Returns:
        Исходный текст.

    Raises:
        CryptoError: При неверном ключе, повреждённых данных или несовпадении тега.
        NotImplementedError: Пока функция не реализована.
    """
    raise NotImplementedError


def encrypt_file(src: Path, dst: Path, key: bytes) -> None:
    """Зашифровать файл AES-GCM.

    Args:
        src: Путь к исходному файлу.
        dst: Путь к зашифрованному файлу.
        key: AES-ключ 16 или 32 байта.

    Raises:
        CryptoError: При ошибках ввода-вывода или шифрования.
        NotImplementedError: Пока функция не реализована.
    """
    raise NotImplementedError


def decrypt_file(src: Path, dst: Path, key: bytes) -> None:
    """Расшифровать файл, зашифрованный ``encrypt_file``.

    Args:
        src: Путь к зашифрованному файлу.
        dst: Путь для расшифрованного файла.
        key: AES-ключ 16 или 32 байта.

    Raises:
        CryptoError: При неверном ключе, повреждённом файле или ошибках ввода-вывода.
        NotImplementedError: Пока функция не реализована.
    """
    raise NotImplementedError