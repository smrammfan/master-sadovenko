# Архітектура та реалізація модуля AI-аватара для цифрової підтримки університету

**Тема кваліфікаційної роботи:** архітектура та реалізація локального AI-аватара (віджет + голосовий і текстовий режим + RAG) для цифрової підтримки абітурієнтів і студентів університету.

**Автор:** Садовенко Максим Юрійович  
**Науковий керівник:** Колдовський В’ячеслав Васильович, канд. екон. наук, доцент, доцент кафедри інформаційних технологій, ІТ СТЕП Університет

---

## Короткий опис проєкту

MVP повністю локального AI-аватара для вбудовування на сайт університету. Користувач спілкується текстом або голосом; відповіді формуються на основі локальної бази знань (RAG) про IT STEP University. Інференс виконується локально: Ollama (LLM), faster-whisper (STT), Piper (TTS). Віджет — Web Component з 3D VRM-аватаром.

**Основні можливості:**

- вбудовування на будь-яку HTML-сторінку одним скриптом;
- текстовий чат і голосовий режим (мікрофон → STT → LLM → TTS → відтворення);
- двомовність: українська та англійська;
- RAG над локальними документами `data/itstep_kb/`.

---

## Вимоги до середовища

- **macOS** (інструкції нижче для macOS; на Linux кроки аналогічні, пакети ставляться через менеджер дистрибутива)
- **Python 3.11+**
- **Ollama** — локальний сервер LLM
- **ffmpeg** — конвертація аудіо з браузера

```bash
brew install ffmpeg
```

### Моделі Ollama

Після встановлення [Ollama](https://ollama.com) завантажте моделі:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Переконайтеся, що Ollama працює (`ollama serve` або запуск через застосунок). API має бути доступний на `http://127.0.0.1:11434`.

Для суворо локального режиму (без хмари Ollama):

```bash
export OLLAMA_NO_CLOUD=1
```

---

## Встановлення та запуск

### 1. Клонування репозиторію

```bash
git clone https://github.com/smrammfan/master-sadovenko.git
cd master-sadovenko
```

### 2. Backend (FastAPI)

```bash
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

За потреби відредагуйте `server/.env` (шляхи до RAG, голосів Piper тощо). Типові значення вже вказані в `.env.example`.

### 3. Голоси Piper (офлайн TTS)

З кореня репозиторію:

```bash
chmod +x voices/download_voice.sh
./voices/download_voice.sh
./voices/download_voice.sh uk_UA-ukrainian_tts-medium
```

Після завантаження мають з’явитися:

- `voices/voice.onnx` + `voices/voice.onnx.json` (англійська)
- `voices/voice_uk.onnx` + `voices/voice_uk.onnx.json` (українська)

### 4. Whisper (офлайн STT)

При першому голосовому запиті `faster-whisper` завантажить модель у `data/whisper_models/`. Потрібен інтернет лише на перше завантаження; далі STT працює офлайн.

### 5. Запуск API

```bash
cd server
source .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 6. Демо в браузері

Відкрийте: **http://127.0.0.1:8000/demo**

Перевірка здоров’я API: **http://127.0.0.1:8000/health**

---

## Вбудовування віджета на сторінку

```html
<script async src="http://127.0.0.1:8000/widget/vendor/es-module-shims/es-module-shims.js"></script>

<script type="importmap">
  {
    "imports": {
      "three": "http://127.0.0.1:8000/widget/vendor/three/three.module.js",
      "three/addons/": "http://127.0.0.1:8000/widget/vendor/three/addons/",
      "@pixiv/three-vrm": "http://127.0.0.1:8000/widget/vendor/three-vrm/three-vrm.module.min.js"
    }
  }
</script>

<script type="module" src="http://127.0.0.1:8000/widget/avatar-widget.js"></script>

<campus-avatar api-base="http://127.0.0.1:8000" language="uk"></campus-avatar>
```

Атрибут `language`: `uk` або `en`.

---

## Структура репозиторію

| Шлях | Призначення |
|------|-------------|
| `server/app/` | FastAPI: чат, голос, RAG, STT, TTS |
| `server/requirements.txt` | Залежності Python |
| `server/.env.example` | Приклад конфігурації |
| `widget/` | Віджет, VRM-моделі, vendor (three.js) |
| `data/itstep_kb/` | База знань (markdown) |
| `data/rag/` | Готові RAG-індекси (`index_en.json`, `index_uk.json`) |
| `voices/` | Скрипт завантаження голосів Piper |

---

## Перебудова RAG-індексу (за потреби)

Якщо змінили файли в `data/itstep_kb/`:

```bash
cd server
source .venv/bin/activate
python scripts/build_rag_index.py --language en
python scripts/build_rag_index.py --language uk
```

---

## Типові проблеми

| Симптом | Що перевірити |
|---------|----------------|
| Помилка LLM | Ollama запущена, модель `llama3.2:3b` завантажена |
| Немає звуку / TTS | Файли в `voices/` завантажені скриптом |
| STT не працює | `ffmpeg` встановлений; перший запуск міг завантажувати Whisper |
| Порожні відповіді | Файли `data/rag/index_*.json` і `data/itstep_kb/*.md` на місці |

---

## Ліцензія та дані

VRM-моделі в `widget/models/vroid_cc0/` — CC0. База знань описує публічну інформацію про IT STEP University для демонстрації RAG.
