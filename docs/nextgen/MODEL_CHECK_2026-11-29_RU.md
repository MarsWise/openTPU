# Проверка моделей Cactus, LFM3 и остальных (29.11.2026, контейнер, без карты)

Класс доказательств: **SOFTWARE VERIFIED / ISA SIMULATED / FRAMEWORK VERIFIED** (тесты на хосте контейнера, 7 ГБ ОЗУ).
Карта, RTL (нет Verilator) и физические замеры в эту проверку **не входят**. Тесты запускались по одному
(параллельный запуск 12 процессов убил два из них по памяти, код 137 — это ограничение контейнера, не ошибка моделей).

## Что лежит на диске (`/mnt/user-data/uploads/ai-models`)

| Папка | Веса есть? | Заметка |
|---|---|---|
| `cactus/Cactus-Compute--needle` | да: `model.safetensors`, `needle-cq4.zip` (254 файла CQ4) | Needle 26M |
| `hf-specialized-2026/lfm3-omni` | **нет** (только `config.json`, `modeling_lfm3.py`, `lfm3_conv.py`, `configuration_lfm3.py`) | текстовый декодер LFM3 тестируется по извлечённым строкам, лежащим у вас в `_claude\lfm3_text`; в этой сессии ссылки на них висят |
| `ouro-1.4b-thinking` | **нет** (`config.json`, `tokenizer.json`) | веса Ouro в `/home/claude/ouro14` (из прошлых сессий) |
| `ocr/PaddleOCR_VL_1.6` | **нет** (код, токенайзер; без safetensors) | веса в `/home/claude/pocr` |
| `audio/hexgrad--Kokoro-82M`, `diffusion/sd-v1-5`, `vision/yolo26n` | да | |

LFM3-Omni по конфигу: текстовый декодер 24 слоя (conv k=7 / sliding 256 / full), hidden 2048, плюс аудио-энкодер (17 слоёв),
depth-декодер (3 слоя, 12 кодбуков), зрение (14 слоёв). **В репозитории реализован и проверен только текстовый декодер**;
аудио, зрение и генерация звука — PLANNED.

## Результаты тестов

| Модель / область | Файл | Результат | Пропуски (причина) |
|---|---|---|---|
| Cactus CQ (TMM CQ, адаптер) | `test_cactus_cq`, `test_cactus_native_cq`, `test_cactus_tmm_gsc_adapter` | 9 + 5 passed | 4: нет `CACTUS_SOURCE` (аудированный чекаут Cactus), 2: нет verilator |
| Needle 26M (CQ4 / int8) | `test_needle` | 5 passed | 2: нет verilator |
| Needle 3 121M | `test_needle3` | 6 passed (после повтора по одному) | — |
| LFM3 текстовый декодер | `test_lfm3` | 8 passed, 1 skipped (verilator), **1 failed**: тест «реальные веса» ссылается на файлы в `_claude\lfm3_text`, не доставленные в контейнер (FileNotFoundError на симлинке); к коду отказ не относится | — |
| LFM2 / LFM2.5-230M | `test_lfm2` | 26 passed | 7: нет `models/LFM2.5-230M`, 6: нет verilator |
| Maple-Preview (троичная MoE) | `test_maple` | 11 passed | — |
| Ouro: раскладка KV, MLP, подготовка, устройство | `test_ouro_kv_layout`, `test_ouro_mlp`, `test_ouro_preparation`, `test_ouro_dev` | 9 + 3 + 3 + 5 passed | 2: нет verilator |
| PaddleOCR-VL | `test_paddleocr_vl` | 2 passed (22 мин) | — |
| Ivonar (шаг Mamba против их `RecurrentMixer`) | `test_ivonar` с `IVONAR_SRC` | 6 passed, ошибка < 2e-3 (FRAMEWORK VERIFIED; случайные веса; чекпойнт не грузился) | — |
| Woof (префикс-проход, 8 блоков) | `test_woof_graph` с `WOOF_DIR` | cos 0,99977, rel L2 0,021 против их numpy-рантайма (ISA SIMULATED) | — |
| ARGMAX на устройстве | `test_resident::test_argmax_rows…` | passed (ничья → первый индекс) | — |
| Планировщик памяти | `test_memplan` | 5 passed | — |

## Что это значит, а что нет

- Cactus Needle и Needle 3: численно сверены на ISA с эталоном Cactus; на карте они уже запускались раньше (`VERIFIED_RESULTS.csv`).
  Формат реального контейнера Cactus (CACT) для Whistle и Mirage не подтверждён: веса есть, исходника эталона нет — **BLOCKED**.
- LFM3: текстовая часть проверена раньше и на карте (cos 0,9999, 8,26 ток/с); сегодняшний отказ — отсутствие весов в этой сессии.
  Чтобы повторить, нужны `_claude\lfm3_text` (≈2,2 ГБ) в контейнере.
- Ни одна из этих проверок не доказывает исполнение на карте; для карты — `r8_all_tests.cmd`, `r8_bench.cmd`.
