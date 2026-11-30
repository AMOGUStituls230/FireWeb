# FireWeb — Локальный ИИ. Чистая скорость. Ноль облака.

[![FireWeb Demo](promo.gif)](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_ru.mp4)

> **Видео со звуком и озвучкой:** 🇷🇺 [Русский](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_ru.mp4) · 🇺🇸 [English](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_en.mp4) · 🇨🇳 [中文](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_zh.mp4)

FireWeb — это **кузнечно-написанный CUDA-движок** для локальных LLM. Без облака. Без подписок. Твой GPU, твоя модель, твоя скорость.

## Цифры (RTX 3050 8GB, Q4_K_M, ctx=4096, FP16 KV, реальный чат)

![Скорость декодирования](assets/speed.png)

| Модель | FireWeb | Ollama | llama.cpp | vs Ollama |
|---|---|---|---|---|
| **Qwen3-4B** | **80.0 ток/с** | 63.0 | 65.5 | **+27%** |
| **Ling-3.0-tiny (MoE)** | **220.0 ток/с** | 123.4 | 139.0 | **+78%** |

![Потребление VRAM](assets/vram.png)

FireWeb потребляет **меньше VRAM, чем Ollama** на той же модели (3.3 ГБ против 3.6 ГБ на Qwen3-4B): единый `.fwb`-файл со встроенными GPU-весами, FP16 KV-кэш и UVA-стриминг эмбеддингов.

## Почему быстро (уровень ядер, а не конфигов)

- **PTX-ядра ручной работы** для каждого горячего пути: Q4 GEMV, grouped attention, MLA, KDA, MoE-роутинг
- **Warp-private attention** — без барьеров блока, без стоек shared-памяти
- **Fused-ядра**: QK-norm + RoPE + запись Q8 KV за один запуск
- **Один файл `.fwb`** — веса, слэбы и метаданные в одном контейнере, загрузка ~1с
- **Авто-конвертация `.gguf`** — укажи GUI любой GGUF — получишь `.fwb`

## Приложение

Минималистичный GUI (как у Ollama, только быстрее внутри):

- **Чат** — ответы в реальном времени, выбор модели, история диалогов
- **Агент** — инструменты, выбор рабочей папки, режимы **strict** (подтверждение каждого рискованного действия) и **full access**
- **MCP** — подключай любые MCP-серверы, инструменты подхватываются автоматически
- **Веб-поиск** — DuckDuckGo из коробки
- **Кастомизация** — темы, акцентные цвета, фоны, настройки генерации
- **Авто-зависимости** — недостающие пакеты ставятся при первом запуске

## Запуск

```bash
pip install -e python
fireweb run models/Qwen3-4B-Q4_K_M.compact.fwb -p "Твой вопрос" --engine rust --max-tokens 200
```

Или бери `.exe` в один клик из **Releases** — движок и GUI уже внутри.

---

*Слоган: Локальный ИИ. Чистая скорость. Ноль облака.*
