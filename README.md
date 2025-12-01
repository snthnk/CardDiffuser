# 🎨 Style Transfer WebUI (ControlNet + IP-Adapter)

Этот проект представляет собой веб-интерфейс (на базе Gradio) для стилизации изображений с использованием **Stable Diffusion 1.5**, **ControlNet** и **IP-Adapter**.

Система позволяет преобразовывать любые изображения в два предустановленных стиля с сохранением композиции и позы:
1.  🧪 **Rick and Morty** (яркий, мультяшный стиль).
2.  🌿 **Studio Ghibli** (живописный, аниме стиль).

## ✨ Особенности

*   **Мульти-контроль:** Использует связку из 4-х ControlNet моделей одновременно (Canny, Depth, OpenPose, Segmentation) для точного сохранения структуры исходного изображения.
*   **IP-Adapter:** Перенос стиля с референсного изображения.
*   **LoRA:** Использование специализированных LoRA-моделей для дообучения стилю.
*   **Gradio UI:** Удобный интерфейс для загрузки картинок и выбора стиля.
*   **Оптимизация:** Автоматическая выгрузка моделей и очистка VRAM.

## 🛠️ Требования

*   **OS:** Windows / Linux
*   **GPU:** NVIDIA с поддержкой CUDA (рекомендуется от 12 ГБ VRAM).
*   **Python:** 3.10+

## 📦 Установка

1.  **Клонируйте репозиторий:**
    ```bash
    git clone https://github.com/your-username/your-repo.git
    cd your-repo
    ```

2.  **Создайте виртуальное окружение:**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Установите PyTorch (с поддержкой CUDA):**
    *Посетите [pytorch.org](https://pytorch.org/) для получения актуальной команды, например:*
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    ```

4.  **Установите остальные зависимости:**
    ```bash
    pip install diffusers transformers accelerate gradio controlnet_aux opencv-python protobuf
    ```

## 📂 Подготовка моделей (Важно!)

Для работы проекта необходимо скачать LoRA-адаптеры с Civitai и поместить их в папку `loras`.

1.  Создайте папку `loras` в корне проекта.
2.  Скачайте файлы по ссылкам ниже и **переименуйте их**, чтобы они соответствовали путям в коде:

| Стиль | Ссылка на Civitai | **Обязательное имя файла** |
| :--- | :--- | :--- |
| **Rick & Morty** | [Скачать модель](https://civitai.com/models/43318/rick-and-morty-characters-and-style-lora) | `rick_and_morty_characters.safetensors` |
| **Studio Ghibli** | [Скачать модель](https://civitai.com/models/6526/studio-ghibli-style-lora) | `ghibli_style_offset.safetensors` |

**Итоговая структура папок должна выглядеть так:**

```text
project_root/
├── app.py
├── loras/
│   ├── rick_and_morty_characters.safetensors
│   └── ghibli_style_offset.safetensors
└── ...
```

> ⚠️ *Остальные модели (SD 1.5, ControlNet, IP-Adapter) скачаются автоматически при первом запуске.*

## 🚀 Запуск

Запустите скрипт командой:

```bash
python app.py
```

После инициализации (может занять несколько минут при первом запуске) в консоли появится ссылка, обычно `http://127.0.0.1:7860`.

## 🎮 Как пользоваться

1.  **Выберите стиль:** Переключите радиокнопку на *Rick and Morty* или *Studio Ghibli*.
2.  **Загрузите референс стиля (Style Image):** Картинка, с которой будет взят цветовой баланс (для IP-Adapter).
3.  **Загрузите исходное изображение (Source Image):** Картинка, которую нужно перерисовать.
4.  Нажмите **"🎨 Сгенерировать"**.

## ⚙️ Технические детали

*   **Разрешение:** Входные изображения ресайзятся и генерируются в разрешении **1024x640**.
*   **Пайплайн:** `StableDiffusionControlNetPipeline`
*   **ControlNets:** Canny, Midas (Depth), OpenPose, SAM (Segmentation).
