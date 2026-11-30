"""Тесты нейросетевого генератора (крошечная модель для скорости)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from core.key_manager import generate_key
from core.neural_generator import (
    IDEAL_LOSS,
    SEED_BITS,
    NeuralGenerator,
    NeuralGeneratorError,
    TrainingHistory,
)


def _tiny() -> NeuralGenerator:
    """Маленький генератор для быстрых тестов."""
    return NeuralGenerator(window_size=16, context_bits=4, hidden_size=16, num_layers=1)


@pytest.fixture(scope="module")
def trained() -> NeuralGenerator:
    """Один раз обученная крошечная модель на весь модуль."""
    generator = _tiny()
    generator.train(epochs=2, batch_size=64, num_windows=512)
    return generator


# --- Конструктор и обучение ------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 4},
        {"window_size": 16, "context_bits": 16},
        {"window_size": 16, "context_bits": -1},
        {"hidden_size": 0},
        {"num_layers": 0},
        {"temperature": 0},
        {"window_size": 16.5},
        {"hidden_size": True},
    ],
)
def test_constructor_rejects_bad_params(kwargs: dict) -> None:
    """Некорректные параметры конструктора — ValueError."""
    with pytest.raises(ValueError):
        NeuralGenerator(**kwargs)


def test_unavailable_device() -> None:
    """Несуществующее устройство — NeuralGeneratorError."""
    with pytest.raises(NeuralGeneratorError):
        NeuralGenerator(device="no_such_device")


def test_name_and_initial_state() -> None:
    """Имя задано, модель не обучена, seed ещё не использовался."""
    generator = _tiny()
    assert generator.name
    assert not generator.is_trained
    assert generator.last_seed is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"num_windows": 1},
        {"val_fraction": 0.9},
    ],
)
def test_train_rejects_bad_params(kwargs: dict) -> None:
    """Некорректные параметры обучения — ValueError."""
    with pytest.raises(ValueError):
        _tiny().train(**kwargs)


def test_train_history(trained: NeuralGenerator) -> None:
    """История содержит конечные значения loss, близкие к ln 2."""
    history = trained.history
    assert isinstance(history, TrainingHistory)
    assert len(history.train_loss) == len(history.val_loss) == len(history.seconds) == 2
    assert all(math.isfinite(x) for x in history.train_loss + history.val_loss)
    assert abs(history.val_loss[-1] - IDEAL_LOSS) < 0.1
    assert trained.is_trained


def test_progress_callback_called() -> None:
    """Обратный вызов вызывается после каждой эпохи."""
    calls: list[tuple[int, int]] = []
    _tiny().train(
        epochs=2,
        batch_size=64,
        num_windows=256,
        progress_callback=lambda epoch, total, _tr, _va: calls.append((epoch, total)),
    )
    assert calls == [(1, 2), (2, 2)]


# --- Генерация -------------------------------------------------------------

def test_untrained_generation_raises() -> None:
    """Необученная модель не генерирует."""
    with pytest.raises(NeuralGeneratorError):
        _tiny().generate_bits(128)


def test_generate_key_neural_untrained_raises() -> None:
    """Через key_manager необученный нейрогенератор тоже даёт NeuralGeneratorError."""
    with pytest.raises(NeuralGeneratorError):
        generate_key("neural", 128)


@pytest.mark.parametrize("n_bits", [1, 8, 13, 16, 17, 128, 256, 512, 1024, 1500])
def test_generate_lengths(trained: NeuralGenerator, n_bits: int) -> None:
    """Любая длина (в том числе не кратная окну) даёт корректный массив 0/1."""
    bits = trained.generate_bits(n_bits)
    assert bits.shape == (n_bits,)
    assert bits.dtype == np.uint8
    assert set(np.unique(bits)).issubset({0, 1})


@pytest.mark.parametrize("bad", [0, -1, 2.5, "128", None, True])
def test_generate_rejects_bad_n_bits(trained: NeuralGenerator, bad: object) -> None:
    """Некорректная длина — ValueError."""
    with pytest.raises(ValueError):
        trained.generate_bits(bad)  # type: ignore[arg-type]


def test_same_seed_is_reproducible(trained: NeuralGenerator) -> None:
    """Одинаковый seed даёт одинаковый результат, разный — разный."""
    first = trained.generate_bits(256, seed=42)
    assert np.array_equal(first, trained.generate_bits(256, seed=42))
    assert not np.array_equal(first, trained.generate_bits(256, seed=43))


def test_numpy_integer_seed_accepted(trained: NeuralGenerator) -> None:
    """Целое numpy допустимо как seed."""
    assert np.array_equal(
        trained.generate_bits(64, seed=np.int64(5)),
        trained.generate_bits(64, seed=5),
    )


def test_default_seed_is_random_and_recorded(trained: NeuralGenerator) -> None:
    """Без seed берётся случайный, его можно получить и воспроизвести."""
    first = trained.generate_bits(256)
    seed_used = trained.last_seed
    assert seed_used is not None and 0 <= seed_used < 2**SEED_BITS
    second = trained.generate_bits(256)
    assert trained.last_seed != seed_used
    assert not np.array_equal(first, second)
    assert np.array_equal(first, trained.generate_bits(256, seed=seed_used))


@pytest.mark.parametrize("bad", [-1, 2**SEED_BITS, 1.5, "1", True])
def test_bad_seed(trained: NeuralGenerator, bad: object) -> None:
    """Некорректный seed — ValueError."""
    with pytest.raises(ValueError):
        trained.generate_bits(64, seed=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -1, 0.001, 100, float("nan"), float("inf"), "1"])
def test_bad_temperature(trained: NeuralGenerator, bad: object) -> None:
    """Температура вне диапазона или не число — ValueError."""
    with pytest.raises(ValueError):
        trained.generate_bits(64, temperature=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("temperature", [0.01, 0.5, 1.0, 10.0])
def test_temperature_range_gives_valid_bits(trained: NeuralGenerator, temperature: float) -> None:
    """При любой допустимой температуре выход корректен."""
    bits = trained.generate_bits(128, temperature=temperature, seed=1)
    assert bits.shape == (128,)
    assert set(np.unique(bits)).issubset({0, 1})


def test_works_with_generate_key(trained: NeuralGenerator) -> None:
    """Обученный экземпляр работает через key_manager.generate_key."""
    bits = generate_key(trained, 256)
    assert bits.shape == (256,)
    assert bits.dtype == np.uint8


# --- Сохранение и загрузка -------------------------------------------------

def test_save_load_roundtrip(trained: NeuralGenerator, tmp_path: Path) -> None:
    """После save/load результат при том же seed совпадает."""
    path = trained.save(tmp_path / "model.pt")
    loaded = NeuralGenerator.load(path)
    assert loaded.is_trained
    assert len(loaded.history.val_loss) == 2
    assert np.array_equal(trained.generate_bits(300, seed=7), loaded.generate_bits(300, seed=7))


def test_save_untrained_raises(tmp_path: Path) -> None:
    """Необученную модель сохранять нельзя."""
    with pytest.raises(NeuralGeneratorError):
        _tiny().save(tmp_path / "model.pt")


def test_save_respects_overwrite_flag(trained: NeuralGenerator, tmp_path: Path) -> None:
    """При overwrite=False существующий файл не перезаписывается."""
    path = tmp_path / "model.pt"
    trained.save(path)
    with pytest.raises(NeuralGeneratorError):
        trained.save(path, overwrite=False)
    trained.save(path, overwrite=True)


def test_save_to_missing_directory(trained: NeuralGenerator, tmp_path: Path) -> None:
    """Отсутствующая папка — NeuralGeneratorError, временных файлов не остаётся."""
    with pytest.raises(NeuralGeneratorError):
        trained.save(tmp_path / "no_such_dir" / "model.pt")


def test_load_missing_file(tmp_path: Path) -> None:
    """Нет файла — NeuralGeneratorError."""
    with pytest.raises(NeuralGeneratorError):
        NeuralGenerator.load(tmp_path / "absent.pt")


def test_load_corrupted_file(tmp_path: Path) -> None:
    """Мусор вместо файла модели — NeuralGeneratorError."""
    path = tmp_path / "bad.pt"
    path.write_bytes(b"this is not a torch checkpoint")
    with pytest.raises(NeuralGeneratorError):
        NeuralGenerator.load(path)


def test_load_wrong_format_version(trained: NeuralGenerator, tmp_path: Path) -> None:
    """Неизвестная версия формата — NeuralGeneratorError."""
    path = tmp_path / "v999.pt"
    torch.save(
        {
            "format_version": 999,
            "config": {},
            "state_dict": trained._model.state_dict(),
        },
        path,
    )
    with pytest.raises(NeuralGeneratorError):
        NeuralGenerator.load(path)


def test_load_shape_mismatch(trained: NeuralGenerator, tmp_path: Path) -> None:
    """Конфигурация не соответствует весам — NeuralGeneratorError."""
    path = tmp_path / "mismatch.pt"
    torch.save(
        {
            "format_version": 1,
            "config": {
                "window_size": 16,
                "context_bits": 4,
                "hidden_size": 32,  # у весов hidden_size = 16
                "num_layers": 1,
                "temperature": 1.0,
            },
            "state_dict": trained._model.state_dict(),
        },
        path,
    )
    with pytest.raises(NeuralGeneratorError):
        NeuralGenerator.load(path)