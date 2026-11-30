"""Пример: обучение нейросетевого генератора и сохранение весов.

Запуск из корня проекта:
    python train_example.py
    python train_example.py --epochs 30 --windows 40000 --out models/neural_lstm.pt

На обычном CPU обучение с параметрами по умолчанию занимает минуты. Если
медленно, уменьшите --windows, --hidden или --epochs.

ВНИМАНИЕ: выход модели не является доказанно криптостойким, это исследуемый
генератор. Для реальных ключей используйте StandardGenerator.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from core.key_manager import bits_to_hex
from core.neural_generator import IDEAL_LOSS, NeuralGenerator, NeuralGeneratorError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы командной строки.

    Args:
        argv: Список аргументов (None — из sys.argv).

    Returns:
        Разобранные аргументы.
    """
    parser = argparse.ArgumentParser(description="Обучение нейросетевого генератора neurokey")
    parser.add_argument("--epochs", type=int, default=20, help="число эпох (по умолчанию 20)")
    parser.add_argument("--batch-size", type=int, default=256, help="размер батча")
    parser.add_argument("--lr", type=float, default=1e-3, help="скорость обучения")
    parser.add_argument("--windows", type=int, default=20_000, help="число обучающих окон")
    parser.add_argument("--window-size", type=int, default=64, help="длина окна в битах")
    parser.add_argument("--context-bits", type=int, default=16, help="контекст между окнами")
    parser.add_argument("--hidden", type=int, default=128, help="размер скрытого слоя LSTM")
    parser.add_argument("--layers", type=int, default=2, help="число слоёв LSTM")
    parser.add_argument("--out", type=str, default="models/neural_lstm.pt", help="куда сохранить веса")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Обучить модель, сохранить веса и показать пример генерации.

    Args:
        argv: Список аргументов (None — из sys.argv).

    Returns:
        Код возврата процесса.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        generator = NeuralGenerator(
            window_size=args.window_size,
            context_bits=args.context_bits,
            hidden_size=args.hidden,
            num_layers=args.layers,
        )
        history = generator.train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            num_windows=args.windows,
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        generator.save(out_path)
    except (NeuralGeneratorError, ValueError, OSError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print(f"\nВеса сохранены: {out_path}")
    print(f"Итоговый val loss: {history.val_loss[-1]:.5f} (эталон ln 2 = {IDEAL_LOSS:.5f})")

    # Демонстрация: воспроизводимость по seed и случайный seed из os.urandom.
    first = generator.generate_bits(256, seed=12345)
    second = generator.generate_bits(256, seed=12345)
    print(f"Одинаковый seed даёт одинаковый результат: {np.array_equal(first, second)}")
    print(f"Пример (seed=12345), 256 бит в hex:\n  {bits_to_hex(first)}")

    random_bits = generator.generate_bits(256)
    print(f"Случайный seed {generator.last_seed}: доля единиц = {random_bits.mean():.3f}")
    print("\nВыход модели не является доказанно криптостойким: это исследуемый генератор.")
    return 0


if __name__ == "__main__":
    sys.exit(main())