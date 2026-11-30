"""Нейросетевой генератор бинарных последовательностей на PyTorch (LSTM).

======================================================================
ПРЕДУПРЕЖДЕНИЕ О БЕЗОПАСНОСТИ
======================================================================
Выход этой модели НЕ является доказанно криптостойким. Это исследуемый
генератор, а не источник ключей для реальной защиты данных.

1. Модель обучается на данных CSPRNG, то есть на последовательностях,
   в которых нечего предсказывать. Оптимум для неё: вероятность 0.5 для
   каждого бита (loss -> ln 2). Всё, что сверх этого, является смещением
   или переобучением модели, а не «качеством».
2. Случайность выхода задаёт только seed (SEED_BITS = 128 бит). Выход —
   детерминированная функция (seed, веса модели), поэтому энтропия
   ключевого материала не превышает энтропии seed при любой запрошенной
   длине. Нейросеть задаёт распределение, но энтропии не добавляет.
   HKDF в key_manager выравнивает распределение, но тоже не добавляет
   энтропии.
3. Для реальных ключей используйте StandardGenerator (CSPRNG ОС).
======================================================================

Воспроизводимость: при одинаковых весах, seed, температуре, версии PyTorch
и оборудовании результат совпадает бит в бит. На другом оборудовании
малые отличия вычислений с плавающей точкой теоретически возможны.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import pickle
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from core.base import KeyGenerator
from core.standard_generator import StandardGenerator

logger = logging.getLogger(__name__)

SEED_BITS: int = 128
"""Размер seed семплирования в битах (по умолчанию берётся из os.urandom)."""

IDEAL_LOSS: float = math.log(2)
"""Loss идеальной модели на случайных данных: ln 2 ≈ 0.6931 (1 бит на бит)."""

BOS_TOKEN: int = 2
"""Служебный токен начала окна (токены 0 и 1 — сами биты)."""

EMBEDDING_DIM: int = 16
MIN_TEMPERATURE: float = 0.01
MAX_TEMPERATURE: float = 10.0
MAX_WINDOW_SIZE: int = 1024
MAX_HIDDEN_SIZE: int = 2048
MAX_NUM_LAYERS: int = 6
CHECKPOINT_FORMAT_VERSION: int = 1

ProgressCallback = Callable[[int, int, float, float], None]
"""Обратный вызов прогресса: (эпоха, всего эпох, train loss, val loss)."""


class NeuralGeneratorError(Exception):
    """Ошибка нейросетевого генератора (необученная модель, некорректный файл и т.д.)."""


@dataclass
class TrainingHistory:
    """История обучения.

    Attributes:
        train_loss: Средний loss на обучающей выборке по эпохам.
        val_loss: Средний loss на валидационной выборке по эпохам.
        seconds: Длительность каждой эпохи, секунды.
    """

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)


def _check_int(name: str, value: object, minimum: int, maximum: int) -> int:
    """Проверить целочисленный параметр и диапазон.

    Raises:
        ValueError: Если значение не целое или вне диапазона.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} должно быть целым числом, получено: {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} должно быть в диапазоне {minimum}..{maximum}, получено: {value}")
    return int(value)


def _check_float(name: str, value: object, minimum: float, maximum: float) -> float:
    """Проверить вещественный параметр и диапазон.

    Raises:
        ValueError: Если значение не число, не конечно или вне диапазона.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} должно быть числом, получено: {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"{name} должно быть в диапазоне {minimum}..{maximum}, получено: {value}")
    return number


class _BitLSTM(nn.Module):
    """Побитовая LSTM-модель: по истории бит выдаёт логит следующего бита."""

    def __init__(self, hidden_size: int, num_layers: int) -> None:
        """Создать модель.

        Args:
            hidden_size: Размер скрытого состояния LSTM.
            num_layers: Число слоёв LSTM.
        """
        super().__init__()
        self.embedding = nn.Embedding(3, EMBEDDING_DIM)  # 0, 1 и BOS
        self.lstm = nn.LSTM(EMBEDDING_DIM, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        tokens: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Прямой проход.

        Args:
            tokens: Токены формы (batch, length), dtype long.
            state: Состояние LSTM (h, c) или None для нулевого.

        Returns:
            Логиты формы (batch, length) и новое состояние LSTM.
        """
        output, new_state = self.lstm(self.embedding(tokens), state)
        return self.head(output).squeeze(-1), new_state


class NeuralGenerator(KeyGenerator):
    """Нейросетевой генератор бит (LSTM) — исследуемый источник ключевого материала.

    ВНИМАНИЕ: выход не является доказанно криптостойким (см. предупреждение
    в начале модуля). Для реальных ключей используйте StandardGenerator.
    """

    def __init__(
        self,
        window_size: int = 64,
        context_bits: int = 16,
        hidden_size: int = 128,
        num_layers: int = 2,
        temperature: float = 1.0,
        device: str = "cpu",
    ) -> None:
        """Создать (необученный) генератор.

        Args:
            window_size: Длина окна в битах (на таких окнах обучается модель).
            context_bits: Сколько последних бит предыдущего окна подаётся
                как контекст при генерации (0 — окна независимы).
            hidden_size: Размер скрытого состояния LSTM.
            num_layers: Число слоёв LSTM.
            temperature: Температура семплирования по умолчанию.
            device: Устройство PyTorch ("cpu" или "cuda").

        Raises:
            ValueError: Если параметры вне допустимых диапазонов.
            NeuralGeneratorError: Если устройство недоступно.
        """
        self._window_size = _check_int("window_size", window_size, 8, MAX_WINDOW_SIZE)
        self._context_bits = _check_int("context_bits", context_bits, 0, self._window_size - 1)
        self._hidden_size = _check_int("hidden_size", hidden_size, 1, MAX_HIDDEN_SIZE)
        self._num_layers = _check_int("num_layers", num_layers, 1, MAX_NUM_LAYERS)
        self._temperature = _check_float("temperature", temperature, MIN_TEMPERATURE, MAX_TEMPERATURE)
        try:
            self._device = torch.device(device)
            self._model = _BitLSTM(self._hidden_size, self._num_layers).to(self._device)
        except (RuntimeError, AssertionError) as exc:
            raise NeuralGeneratorError(f"Устройство {device!r} недоступно: {exc}") from exc
        self._trained = False
        self._history = TrainingHistory()
        self._last_seed: int | None = None

    # ------------------------------------------------------------------
    # Свойства
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Имя генератора."""
        return "Neural (LSTM)"

    @property
    def window_size(self) -> int:
        """Длина окна в битах."""
        return self._window_size

    @property
    def is_trained(self) -> bool:
        """Обучена ли модель (или загружена из файла)."""
        return self._trained

    @property
    def history(self) -> TrainingHistory:
        """История обучения (пустая, если обучения не было)."""
        return self._history

    @property
    def last_seed(self) -> int | None:
        """Seed последней генерации (для воспроизведения эксперимента)."""
        return self._last_seed

    # ------------------------------------------------------------------
    # Обучение
    # ------------------------------------------------------------------

    def train(
        self,
        epochs: int = 20,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        num_windows: int = 20_000,
        val_fraction: float = 0.1,
        progress_callback: ProgressCallback | None = None,
    ) -> TrainingHistory:
        """Обучить модель на последовательностях StandardGenerator.

        Эталонный поток бит режется на ``num_windows`` окон по ``window_size``
        бит. Модель учится предсказывать каждый бит окна по предыдущим
        (teacher forcing, потеря — бинарная кросс-энтропия).

        Args:
            epochs: Число эпох.
            batch_size: Размер батча.
            learning_rate: Скорость обучения Adam.
            num_windows: Общее число окон (обучение + валидация).
            val_fraction: Доля окон для валидации (0.01–0.5).
            progress_callback: Необязательный обратный вызов после каждой эпохи.

        Returns:
            История обучения.

        Raises:
            ValueError: Если параметры вне допустимых диапазонов.
            NeuralGeneratorError: Если loss стал нечисловым (NaN/inf).
        """
        epochs = _check_int("epochs", epochs, 1, 10_000)
        batch_size = _check_int("batch_size", batch_size, 1, 65_536)
        learning_rate = _check_float("learning_rate", learning_rate, 1e-8, 1.0)
        num_windows = _check_int("num_windows", num_windows, 2, 5_000_000)
        val_fraction = _check_float("val_fraction", val_fraction, 0.01, 0.5)

        n_val = max(1, int(num_windows * val_fraction))
        n_train = num_windows - n_val
        if n_train < 1:
            raise ValueError("Слишком мало окон для обучения и валидации")

        # Обучающие данные: поток бит эталонного CSPRNG, нарезанный на окна.
        bits = StandardGenerator().generate_bits(num_windows * self._window_size)
        windows = torch.from_numpy(bits.reshape(num_windows, self._window_size).astype(np.int64))
        windows = windows.to(self._device)
        bos = torch.full((num_windows, 1), BOS_TOKEN, dtype=torch.long, device=self._device)
        inputs = torch.cat([bos, windows[:, :-1]], dim=1)  # BOS, b0, ..., b(L-2)
        targets = windows.to(torch.float32)                # b0, ..., b(L-1)
        train_in, val_in = inputs[:n_train], inputs[n_train:]
        train_tg, val_tg = targets[:n_train], targets[n_train:]

        optimizer = torch.optim.Adam(self._model.parameters(), lr=learning_rate)
        loss_fn = nn.BCEWithLogitsLoss()
        n_params = sum(p.numel() for p in self._model.parameters())
        logger.info(
            "Старт обучения: %d параметров, %d окон по %d бит (train %d / val %d), "
            "эпох %d, батч %d. Эталонный loss для случайных данных: ln 2 = %.4f",
            n_params, num_windows, self._window_size, n_train, n_val,
            epochs, batch_size, IDEAL_LOSS,
        )

        history = TrainingHistory()
        started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            epoch_started = time.perf_counter()
            self._model.train()
            permutation = torch.randperm(n_train, device=self._device)
            total = 0.0
            for start in range(0, n_train, batch_size):
                index = permutation[start:start + batch_size]
                logits, _ = self._model(train_in[index])
                loss = loss_fn(logits, train_tg[index])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * index.numel()

            train_loss = total / n_train
            val_loss = self._evaluate(val_in, val_tg, batch_size, loss_fn)
            if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
                raise NeuralGeneratorError(
                    f"Loss стал нечисловым на эпохе {epoch}: train={train_loss}, val={val_loss}"
                )

            epoch_seconds = time.perf_counter() - epoch_started
            history.train_loss.append(train_loss)
            history.val_loss.append(val_loss)
            history.seconds.append(epoch_seconds)
            eta = (time.perf_counter() - started) / epoch * (epochs - epoch)
            logger.info(
                "Эпоха %d/%d (%.0f%%) | train loss %.5f | val loss %.5f | %.1f с | осталось ≈ %.0f с",
                epoch, epochs, 100 * epoch / epochs, train_loss, val_loss, epoch_seconds, eta,
            )
            if progress_callback is not None:
                progress_callback(epoch, epochs, train_loss, val_loss)

        self._model.eval()
        self._trained = True
        self._history = history
        logger.info(
            "Обучение завершено за %.1f с. Итоговый val loss %.5f (эталон ln 2 = %.5f, "
            "разница %+.5f). Рост val loss выше ln 2 указывает на переобучение.",
            time.perf_counter() - started, history.val_loss[-1], IDEAL_LOSS,
            history.val_loss[-1] - IDEAL_LOSS,
        )
        return history

    @torch.no_grad()
    def _evaluate(self, inputs: Tensor, targets: Tensor, batch_size: int, loss_fn: nn.Module) -> float:
        """Средний loss на выборке без обновления весов."""
        self._model.eval()
        total = 0.0
        for start in range(0, inputs.shape[0], batch_size):
            logits, _ = self._model(inputs[start:start + batch_size])
            total += loss_fn(logits, targets[start:start + batch_size]).item() * logits.shape[0]
        return total / inputs.shape[0]

    # ------------------------------------------------------------------
    # Генерация
    # ------------------------------------------------------------------

    def generate_bits(
        self,
        n_bits: int,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Сгенерировать ``n_bits`` бит авторегрессией по окнам.

        Выход — детерминированная функция (seed, веса, температура): энтропия
        результата не превышает энтропии seed (см. предупреждение в модуле).

        Args:
            n_bits: Количество бит (любая положительная длина).
            temperature: Температура семплирования (0.01–10); None — значение
                из конструктора. Низкая температура усиливает смещения модели,
                высокая приближает вероятности к 0.5.
            seed: Seed семплирования (0 ≤ seed < 2**128). None — случайный
                seed из os.urandom. Использованный seed доступен в ``last_seed``.

        Returns:
            Одномерный массив uint8 со значениями 0/1 длиной ``n_bits``.

        Raises:
            ValueError: Если ``n_bits``, температура или seed некорректны.
            NeuralGeneratorError: Если модель не обучена или выдала нечисловой результат.
        """
        self._check_n_bits(n_bits)
        if not self._trained:
            raise NeuralGeneratorError("Модель не обучена: вызовите train() или load()")
        temp = self._temperature if temperature is None else _check_float(
            "temperature", temperature, MIN_TEMPERATURE, MAX_TEMPERATURE
        )
        used_seed = self._resolve_seed(seed)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(used_seed)))

        total = int(n_bits)
        output = np.empty(total, dtype=np.uint8)
        filled = 0
        self._model.eval()
        with torch.no_grad():
            while filled < total:
                context_len = min(self._context_bits, filled)
                context = output[filled - context_len:filled]
                n_new = min(total - filled, self._window_size - context_len)
                output[filled:filled + n_new] = self._sample_window(context, n_new, temp, rng)
                filled += n_new

        self._last_seed = used_seed
        return output

    @staticmethod
    def _resolve_seed(seed: int | None) -> int:
        """Вернуть seed: заданный вручную (с проверкой) или из os.urandom."""
        if seed is None:
            return int.from_bytes(os.urandom(SEED_BITS // 8), "big")
        return _check_int("seed", seed, 0, 2**SEED_BITS - 1)

    def _sample_window(
        self,
        context: np.ndarray,
        n_new: int,
        temperature: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Сгенерировать ``n_new`` бит при заданном контексте.

        Последовательность модели: BOS, контекст, затем по одному новому биту.
        Её длина не превышает ``window_size`` — длину обучающих окон.

        Args:
            context: Последние уже сгенерированные биты (может быть пустым).
            n_new: Сколько новых бит сгенерировать.
            temperature: Температура семплирования.
            rng: Генератор случайных чисел семплирования.

        Returns:
            Массив uint8 длиной ``n_new``.

        Raises:
            NeuralGeneratorError: Если модель выдала нечисловую вероятность.
        """
        prefix = np.concatenate(([BOS_TOKEN], context.astype(np.int64)))
        tokens = torch.from_numpy(prefix).to(self._device).unsqueeze(0)
        logits, state = self._model(tokens)
        logit = logits[0, -1]

        uniforms = rng.random(n_new)
        result = np.empty(n_new, dtype=np.uint8)
        for i in range(n_new):
            probability = torch.sigmoid(logit / temperature).item()
            if not math.isfinite(probability):
                raise NeuralGeneratorError("Модель выдала нечисловую вероятность")
            bit = 1 if uniforms[i] < probability else 0
            result[i] = bit
            if i + 1 < n_new:
                next_token = torch.tensor([[bit]], dtype=torch.long, device=self._device)
                logits, state = self._model(next_token, state)
                logit = logits[0, -1]
        return result

    # ------------------------------------------------------------------
    # Сохранение и загрузка
    # ------------------------------------------------------------------

    def save(self, path: str | Path, overwrite: bool = True) -> Path:
        """Сохранить веса и конфигурацию обученной модели.

        Запись атомарная: сначала временный файл, затем замена.

        Args:
            path: Путь к файлу (например, ``models/neural_lstm.pt``).
            overwrite: Разрешить перезапись существующего файла.

        Returns:
            Путь к сохранённому файлу.

        Raises:
            NeuralGeneratorError: Если модель не обучена, файл существует
                (и ``overwrite=False``) или запись не удалась.
        """
        if not self._trained:
            raise NeuralGeneratorError("Нельзя сохранить необученную модель")
        target = Path(path)
        if target.exists() and not overwrite:
            raise NeuralGeneratorError(
                f"Файл уже существует: {target} (укажите overwrite=True для перезаписи)"
            )
        checkpoint: dict[str, Any] = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "config": {
                "window_size": self._window_size,
                "context_bits": self._context_bits,
                "hidden_size": self._hidden_size,
                "num_layers": self._num_layers,
                "temperature": self._temperature,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self._model.state_dict().items()},
            "history": {
                "train_loss": list(self._history.train_loss),
                "val_loss": list(self._history.val_loss),
                "seconds": list(self._history.seconds),
            },
        }
        temporary = target.with_name(target.name + ".tmp")
        try:
            torch.save(checkpoint, temporary)
            os.replace(temporary, target)
        except (OSError, RuntimeError) as exc:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
            raise NeuralGeneratorError(f"Не удалось сохранить модель в {target}: {exc}") from exc
        logger.info("Модель сохранена: %s", target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> NeuralGenerator:
        """Загрузить обученную модель из файла, созданного ``save``.

        Файл читается в безопасном режиме (``weights_only=True``): допускаются
        только тензоры и простые типы, произвольный код не выполняется.

        Args:
            path: Путь к файлу модели.
            device: Устройство PyTorch.

        Returns:
            Готовый к генерации экземпляр.

        Raises:
            NeuralGeneratorError: Если файл не найден, повреждён или не подходит.
        """
        target = Path(path)
        if not target.is_file():
            raise NeuralGeneratorError(f"Файл модели не найден: {target}")
        try:
            checkpoint = torch.load(target, map_location="cpu", weights_only=True)
        except FileNotFoundError as exc:
            raise NeuralGeneratorError(f"Файл модели не найден: {target}") from exc
        except Exception as exc:  # torch бросает разные типы ошибок на битых файлах
            raise NeuralGeneratorError(
                f"Не удалось прочитать файл модели {target}: {exc}"
            ) from exc
        if not isinstance(checkpoint, dict):
            raise NeuralGeneratorError("Некорректный файл модели: неожиданная структура")
        config = checkpoint.get("config")
        state = checkpoint.get("state_dict")
        if (
            checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION
            or not isinstance(config, dict)
            or not isinstance(state, dict)
        ):
            raise NeuralGeneratorError("Некорректный файл модели: неизвестный формат или версия")

        try:
            generator = cls(
                window_size=config["window_size"],
                context_bits=config["context_bits"],
                hidden_size=config["hidden_size"],
                num_layers=config["num_layers"],
                temperature=config["temperature"],
                device=device,
            )
            generator._model.load_state_dict(state, strict=True)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise NeuralGeneratorError(f"Некорректный файл модели: {exc}") from exc

        history = checkpoint.get("history")
        if isinstance(history, dict):
            generator._history = TrainingHistory(
                train_loss=[float(x) for x in history.get("train_loss", [])],
                val_loss=[float(x) for x in history.get("val_loss", [])],
                seconds=[float(x) for x in history.get("seconds", [])],
            )
        generator._model.eval()
        generator._trained = True
        logger.info("Модель загружена: %s", target)
        return generator