# Инструкции по разработке, сборке и тестированию

## 1. Подготовка окружения на хосте (Apple Silicon Mac)
Для работы конвертера весов и запуска эталонных тестов на Mac установи Python-зависимости (в изолированном `venv`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch safetensors transformers numpy
```

## 2. Экспорт и квантование модели (tools/export.py)
Скрипт должен поддерживать конвертацию моделей из HuggingFace в формат .g4lm (Big-Endian):


```bash
python3 tools/export.py \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --out build/smollm2-135m.g4lm \
  --seq-len 1024
```

### Требования к export.py:
Строго записывать все заголовки, таблицы токенизатора, scales и float32-тензоры в Big-Endian (>I, >f, numpy.dtype('>f4')).

Выравнивать смещение каждого тензора в файле по границе 32 байта (дополнять нулями 0x00).

Склеивать q_proj, k_proj, v_proj в единый тензор wqkv, а gate_proj и up_proj — в единый тензор w_gate_up.

Проверять кратность внутренних размерностей (dim, hidden_dim) числу 32; при несовпадении дополнять матрицы нулевыми столбцами/строками с обновлением метаданных.

## 3. Сборка на хост-машине (Apple Silicon Mac, BACKEND_SCALAR)
Для быстрой отладки логики, токенизатора и проверки Big-Endian парсера собирай код на Mac в скалярном режиме:


```bash
clang -O2 -std=c11 -Wall -Wextra -DHOST_LITTLE_ENDIAN \
  src/ppc_llm.c -lm -o build/ppc_llm_host
```
Запуск проверки на хосте:


```bash
./build/ppc_llm_host build/smollm2-135m.g4lm -n 64 -p "Explain what a microprocessor is in two sentences."
```

Интерактивный многоходовой чат в формате ChatML (`-m chat`, опциональный системный промпт `-s`):

```bash
./build/ppc_llm_host build/smollm2-135m.g4lm -m chat -n 128 -t 0.7 -s "You are a concise assistant."
```

Экспорт и запуск моделей Qwen2.5 (`arch_type=2`, с `bqkv` QKV-bias) или SmolLM2-360M:

```bash
python3 tools/export.py --model Qwen/Qwen2.5-0.5B-Instruct --out build/qwen2.5-0.5b.g4lm --seq-len 1024 --verify
./build/ppc_llm_host build/qwen2.5-0.5b.g4lm -m chat -n 128 -t 0.7
```

## 4. Сборка для iBook G4 (PowerPC MPC7447 / Mac OS X 10.5 Leopard)
Вариант А: Нативная сборка и автоматическая верификация на iBook G4 (через MacPorts / Tigerbrew GCC)
Скопируй `src/`, `tests/`, `tools/g4_verify.sh`, `Makefile` и `build/smollm2-135m.g4lm` на iBook G4 и выполни:

```bash
sh tools/g4_verify.sh build/smollm2-135m.g4lm gcc-mp-12
```

Скрипт соберёт `build/ppc_llm_g4` и `build/test_kernels_g4`, прогонит юнит-тесты (`BACKEND_ALTIVEC` vs `BACKEND_SCALAR <= 1e-3`), выполнит greedy-генерацию на `"The capital of France is"` (`-n 64 -t 0.0`), проверит пословное совпадение с эталоном Apple Silicon и выведет скорость `tok/s`.

Ручная сборка на iBook G4:

```bash
gcc-mp-12 -O3 -std=c11 -mcpu=7450 -mtune=7450 -maltivec -mabi=altivec \
  -fno-math-errno \
  src/ppc_llm.c -lm -o build/ppc_llm_g4
```

На Apple Silicon хосте можно также проверить синтаксис и типы AltiVec-ядер для PowerPC Big-Endian без кросс-линковщика:

```bash
make check_altivec
```

(Примечание: не использовать -ffast-math глобально, если он ломает проверку NaN в Softmax; предпочтительнее -O3 -mcpu=7450 -mtune=7450 -maltivec -mabi=altivec -fno-math-errno.)

### Вариант Б: Кросс-компиляция с хост-машины (если установлен powerpc-apple-darwin9-gcc)

```bash
powerpc-apple-darwin9-gcc -O3 -std=c11 -mcpu=7450 -mtune=7450 -maltivec -mabi=altivec \
  -fno-math-errno src/ppc_llm.c -lm -o build/ppc_llm_g4
```

## 5. Верификация математики (обязательный этап)
Перед переносом бинарника на G4 убедись, что:

tests/test_kernels.c проходит на хосте (проверка упаковки/распаковки Q4_G4, работы x_sum_block коррекции нулевой точки, GQA и RoPE).

Вывод ppc_llm_host при температуре 0.0 (greedy decoding) на промпте "The capital of France is" совпадает с эталонным запуском модели в PyTorch (transformers).

На iBook G4 при температуре 0.0 вывод ppc_llm_g4 слово в слово совпадает с выводом ppc_llm_host.