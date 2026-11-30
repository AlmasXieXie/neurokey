# neurokey

Магистерский проект: «Разработка системы криптографической защиты данных
с использованием нейросетевых методов генерации ключей».

Нейросетевой генератор рассматривается как **исследуемый источник ключевого
материала** и не считается гарантией стойкости. Ключ AES (128/256 бит)
выводится из материала через HKDF, шифрование выполняется стандартным AES-GCM.
Эталон для сравнения — CSPRNG (`secrets` / `os.urandom`).

## Требования

- Python 3.12
- Tkinter (для CustomTkinter; на Linux: `sudo apt install python3-tk`)

## Установка

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск

```bash
python main.py
```

Пока GUI не реализован, приложение сообщит об этом и завершится с кодом 1.

## Тесты

```bash
pytest
```

## Структура

| Путь | Назначение |
|------|-----------|
| `core/base.py` | абстрактный `KeyGenerator` |
| `core/standard_generator.py` | эталонный CSPRNG |
| `core/neural_generator.py` | нейросетевой генератор |
| `core/key_manager.py` | форматы бит/байт/hex, вывод AES-ключа (HKDF) |
| `core/crypto.py` | AES-GCM для текста и файлов |
| `core/analyzer.py` | статистические тесты случайности |
| `core/benchmark.py` | сравнение генераторов |
| `gui/` | интерфейс CustomTkinter |
| `tests/` | тесты pytest |