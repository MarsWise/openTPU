# Все ТЗ и история: что просили, что сделано, что отложено, что не сделано (29.11.2026)

Собрано из: описания проекта (мастер-промпт, 24 части), документов проекта `claude/*` (43 файла), прошлых чатов
(«Copilot OpenTPU project analysis» 19.10–8.11 и последующие), `docs/nextgen/*`, `VERIFIED_RESULTS.csv`. Пересказ
чатов не заменяет первоисточников: пути указаны. Уровни: SOURCE · SW (программно) · ISA · RTL (Verilator) · FRAME (эталон
fp32 / фреймворк) · ROUTE (Vivado) · PHYS (карта, ECC 0/0) · NOT RUN · BLOCKED. Классы не смешиваются.

## 1. Какие ТЗ были (в порядке появления)

| ТЗ | От кого / когда | Суть | Где лежит |
|---|---|---|---|
| Мастер-промпт, 24 части | пользователь, 16–24.10 | аппаратно-первый ускоритель: LLM, BitNet, CNN/YOLO, VLM, VLA, MoE/MTP, vLLM; публикация только в форк, без записи в upstream; плата/Vivado/PCIe только с разрешения | описание проекта; `PROJECT_HANDOFF.md`, `NEXT_STEPS.md` |
| R6 | 24.10 | всё на плате, на хосте без вычислений | `claude/R6_PLAN.md` |
| Bonsai / r7 | 31.10 | ternary-форматы, сборки r7 | `HANDOFF_R7_BONSAI_2026-10-31_RU.md` |
| Мастер-план r8 (Codex) | 1.11 | граница FPGA-only, этапы 0–7 | `docs/nextgen/r8/MASTER_PLAN_R8_RU.md` |
| Расширение r8 | 1.11 | MiniCPM5, Dory 1.0 4B, Granite 4.2, Ouro, Cactus | `EXPANSION_PLAN_2026-11-01_RU.md` |
| Дополнение r8 (Claude) | 1.11 | steering, ReasonLite / FunctionGemma / PaddleOCR-VL / Bonsai 2 9B, VLA, FFN pruning, KV 4/8 бит, speculative, sparse MoE, RTL | `TZ_ADDENDUM_2026-11-01_RU.md` |
| Задание Codex: Kokoro, MusicGen, SD 1.5 | 17.11 | три генеративные модели FPGA-only на r8, патчи ISA-проверенные | `claude/CODEX_TASK_TTS_MUSIC_SD_2026-11-17.md` |
| Распоряжения пользователя | весь период | русский, коротко; прошивку, Vivado, rescan, MRS делает пользователь только после «да»; пуш только `MarsWise/openTPU`; никакого `trust_remote_code`/pickle; скачивание ≤ 2 МБ/с; ненулевой ECC = НЕ ДОСТОВЕРНО; пароли не писать | память проекта |
| Сегодняшняя команда | 29.11 | довести: YOLO26n граф + COCO, сверки MiniCPM-V/LFM8B/SD, Ivonar/Whistle/Mirage/Woof/MusicGen, strict-fpga для 6 скриптов, планировщик памяти, бенчмарки; «проверь все модели Cactus LFM3 и другие»; разрешение запустить код Ivonar | этот чат |

## 2. Сделано (с уровнем)

**Железо и сборки.** r8 m8 133,33 МГц на карте: build `16b4564a-lean`, CFG `81dc3958`, WNS +0,015 / WHS +0,028 (ROUTE+PHYS).
RTL (Verilator == ISA, на момент их запуска): V_RAND, TMM CQ1–CQ4, QST Q4/T4, LDX + билинейная выборка, atan/atan2 в TFN, BFLY (Адамар),
AFF (fused affine), GRQ QUAD 2 строки, плотные триты T5. RTL-регрессия на текущем HEAD **не запускалась**.

**Модели на карте (PHYS, ECC 0/0, детали в `VERIFIED_RESULTS.csv`, `BENCHMARKS.md`).** Qwen3 / Qwen3.5 / LFM2 / LFM2.5-230M / Granite /
Dory / Ouro / BitNet 2B4T / Bonsai 2 (2B 14,5 ток/с, 4B 10,1, 1-бит 2,04) / Needle 26M и Needle 3 (16/16 токенов) / LFM2.5-8B-A1B (13,2) /
MiniCPM-V 35B-A3B с картинкой (5,1) / PaddleOCR-VL (текст == эталон) / SD 1.5 LCM 512 px (44 с) / YOLOX-Nano strict (COCO-500 mAP 0,283) /
SmolVLA, Diffusion Policy (100 % MAC на карте) / vLLM-платформа (BitNet 4 слота). Блокер ECC на DDR3 найден и обойдён пресетом `drv40_nom40`
(пресет в скриптах, не в сборке).

**Код этой сессии (29.11), коммит `c2aaa43d` + последующий.**
- `--strict-fpga` / `--strict-fpga-only` у всех шести оставшихся скриптов; аудит `host_audit.py`: 0 пропусков (SW).
- Освобождение буферов по времени жизни (`reuse_arena`): побитово, −47 % на малом UNet (ISA); реальный 512 px NOT RUN.
- YOLO26n: `onnx_device.py` (свёртки на устройство, остальное — хост, честно «не целиком FPGA»), `yolo26_card.py`, `r8_yolo26.cmd` (ISA на синтетике; карта и COCO NOT RUN).
- Сверка текста MiniCPM-V с HF (`ref_text_compare.py`, `r8_minicpmv.cmd REF=1`; NOT RUN).
- Бенчмарки: `BENCHMARKS.md` (из CSV), набор `r8_bench.cmd` (NOT RUN на этой сборке).

**Новое в этом ходу (30.11 UTC 29.11).**
- Ivonar: сверка шага Mamba с рантаймом их репозитория (`RecurrentMixer`), по вашему разрешению, код прочитан по импортам и запущен
  без их `__init__` (веб-сервер не нужен): `tests/test_ivonar.py` 6 passed, ошибка < 2e-3. Класс: FRAMEWORK VERIFIED (случайные веса, 6 токенов с состоянием). Чекпойнт не загружался.
- ARGMAX на устройстве: `Graph.argmax_rows` (ядро `argmax_rows_k`), совпадение с numpy, включая ничьи, на ISA; подключено в `needle3_card.py` (хост читает 2 слова вместо строки логитов). Карта NOT RUN.
- Woof: `opentpu/woof_graph.py`, префикс-проход трансформера (8 блоков, d=448, 7 голов) на resident-графе против numpy-рантайма Woof: cos 0,99977 (ISA SIMULATED, 12 строк). Цикл покадрового декода, flow-голова и декодер SEANet не лоуэрены.
- MusicGen-small: один слой декодера (самовнимание + кросс-внимание + FFN) на ISA против `MusicgenDecoderLayer` из transformers: cos 0,99999 (ISA SIMULATED; веса слоя 0 из `_claude/musicgen_fp16`).
- Планировщик памяти нескольких моделей: `opentpu/memplan.py` (раскладка по адресам, LRU-вытеснение, оценка трафика), 5 тестов (SW; оценка, не замер).

## 3. Проверка моделей Cactus / LFM3 / прочих (29.11, контейнер, по тестам)

См. раздел 5 `docs/nextgen/MODEL_CHECK_2026-11-29_RU.md`.

## 4. Отложено (по решению или по условию)

- Upstream FeSens `d84db557`: 60 конфликтов, отложено; сегодняшний HEAD upstream не проверен (нет доступа к GitHub FeSens из этой сессии).
- C2 (PAIR/QUAD + GSC) — после замера GRQ; C6 PCIe MSI/litepcie — решение пользователя; C9 int16-активации — только если hi+lo не хватит; 6-битный V.
- Пересборка с терминацией канала 0 DDR3 (корень ECC), `drv40_nom40` как постоянный режим — нужен ещё sweep на самой тяжёлой нагрузке.
- Диффузия/SmolVLA замкнутый цикл в симуляторе робота (по ТЗ — без реального робота).

## 5. Не сделано (и почему)

| Пункт | Причина |
|---|---|
| YOLO26n целиком в resident-графе на карте, COCO | внимание и голова на хосте; нужен ваш запуск `r8_yolo26.cmd` и COCO val2017 на хосте |
| Эталон LFM2.5-8B (fp32) | не помещается в ~7–8 ГБ ОЗУ контейнера |
| Whistle, Mirage | в папке только веса и конфиг; исходника эталонной реализации (Cactus C++) нет — BLOCKED |
| Woof: покадровый цикл, flow-голова, декодер | большой объём; префикс-проход готов |
| MusicGen | сделан только слой декодера 0 (ISA, cos 0,99999 к transformers, `musicgen_graph.py`); T5-энкодер, 4 кодбука с delay pattern, CFG, сэмплинг, EnCodec, KV-декод — нет; лицензия CC-BY-NC |
| ARGMAX на устройстве в `llm_card` (не-resident модели) | у этих моделей нет resident-графа декода; пик остаётся на хосте и так заявлен |
| Единый аудит «0 вычислений на хосте» на уровне бэкенда с негативными тестами | не сделан; есть только `host_audit.py` (наличие опции) |
| MTP: первый токен префилла, LFM2: позиции до `conv_k−1`, MoE без хоста | не сделано |
| Полная регрессия pytest и RTL на HEAD | RTL: нет Verilator в контейнере; полный pytest: контейнер с 7 ГБ ОЗУ валит параллельные тяжёлые тесты |
| CDC sign-off, пересборка Vivado | только пользователь |
| Физические замеры новых путей | NOT RUN: нужен запуск пользователем |

## 6. Открытые вопросы к вам

1. Ветка пуша: ТЗ называет `feature/nextgen-hardware-first-vla-bitnet-vllm`, фактически `feature/r7-fpga`.
2. DDR3: `drv40_nom40` постоянно (пересборка) или пресет.
3. Upstream: доступ к FeSens или проверка вами; решение по `d84db557`.
4. Пороги: huihui nvfp4 (0,9669 vs 0,97) и FunctionGemma (0,9664 vs 0,98).
5. Whistle/Mirage: есть ли исходник Cactus-движка для этих моделей.
6. Лицензии: Woof (некоммерческая), MusicGen (CC-BY-NC) — вы разрешили работать с ними (29.11).
7. Запуск у вас: `r8_rtl_regress.cmd`, `r8_sd.cmd`, `r8_bench.cmd`, `r8_yolo26.cmd`.
8. Уборка: `C:\myOpenTPU\_claude\sd_shards` (1,7 ГБ).
