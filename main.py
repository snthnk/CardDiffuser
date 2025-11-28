import gradio as gr
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
import torch
import gc
from PIL import Image

# Добавляем импорт для нашего ImageGenerator
import torch
import os
from PIL import Image
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    AutoencoderKL,
    UniPCMultistepScheduler
)
from diffusers.utils import load_image, make_image_grid
from controlnet_aux import (
    CannyDetector,
    MidasDetector,
    OpenposeDetector,
    SamDetector,
    LineartDetector,
    MLSDdetector,
    NormalBaeDetector
)

CONTROLNET_MODELS = {
    "canny": "lllyasviel/sd-controlnet-canny",
    "depth": "lllyasviel/control_v11f1p_sd15_depth",
    "openpose": "lllyasviel/control_v11p_sd15_openpose",
    "scribble": "lllyasviel/control_v11p_sd15_scribble",
    "lineart": "lllyasviel/control_v11p_sd15_lineart",
    "mlsd": "lllyasviel/control_v11p_sd15_mlsd",
    "normal": "lllyasviel/control_v11p_sd15_normalbae",
    "seg": "lllyasviel/sd-controlnet-seg"
}

DETECTOR_CLASSES = {
    "canny": CannyDetector,
    "depth": MidasDetector,
    "openpose": OpenposeDetector,
    "lineart": LineartDetector,
    "mlsd": MLSDdetector,
    "normal": NormalBaeDetector,
    "seg": SamDetector
}

RICKMORTY_CONFIG = {
    "CACHE_DIR": r"stable_diffusion_35",
    "IMAGE_SIZE": 768,
    "CANNY_RESOLUTION": 768,
    "dtype": torch.float32,
    "model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    'LORA_PATH': "./loras/rick_and_morty_characters.safetensors",
    "controlnets": ["canny", "depth", "openpose", "seg"],
    "ip-adapter": ("h94/IP-Adapter", "models", "ip-adapter_sd15.bin"),
    "vae": "stabilityai/sd-vae-ft-mse",
    "prompt": "comic book art, rick and morty style, vibrant saturated colors, ((simple background)), bold outlines, angular facial features, simple geometric shapes, limited color palette, rough sketch lines, visible brush strokes, cartoon network aesthetic, adult swim, digital painting",
    "negative_prompt": "(worst quality, low quality, normal quality, lowres, low details, oversaturated, undersaturated, overexposed, underexposed, grainy, blurry, bad anatomy, bad hands, missing fingers, extra digit, fewer digits, cropped, worst quality, jpeg artifacts, signature, watermark, username, artist name), (ugly, (detailed background), deformed, disfigured, poorly drawn hands, poorly drawn face, mutated, extra limb, missing limb, floating limbs, disconnected limbs, malformed hands, long neck), 3D, realistic, photo, photorealistic, hyperrealistic, anime, manga, detailed background, professional, masterpiece, traditional art, painting, sketch, (text, letters, words), doll, plastic, cartoonish, disney style, anime style, western animation, smooth shading, gradient, soft edges",
    "guidance_scale": 12,
    "controlnet_conditioning_scale": [0.4, 0.9, 0.9, 0.5],
    "num_inference_steps": 60,
    "num_images_per_prompt": 2,
    "ip_adapter_scale": 0.7,
    'lora_scale': 0.8
}

GHIBLI_CONFIG = {
    "CACHE_DIR": r"stable_diffusion_35",
    "IMAGE_SIZE": 768,
    "CANNY_RESOLUTION": 768,
    "dtype": torch.float32,
    "model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    'LORA_PATH': "./loras/ghibli_style_offset.safetensors",
    "controlnets": ["canny", "depth", "openpose", "seg"],
    "ip-adapter": ("h94/IP-Adapter", "models", "ip-adapter_sd15.bin"),
    "vae": "stabilityai/sd-vae-ft-mse",
    "prompt": "masterpiece, best quality, studio ghibli style, hayao miyazaki art, whimsical fantasy, soft watercolor backgrounds, detailed painterly style, expressive characters, natural lighting, vibrant muted colors, hand-drawn aesthetic, cinematic composition, dreamlike atmosphere",
    "negative_prompt": "3D, realistic, photorealistic, western animation, disney style, anime screenshot, low quality, blurry, oversaturated, sharp edges, hard shadows, photo, CGI, bad anatomy, text, watermark, modern architecture, dark fantasy",
    "guidance_scale": 12,
    "controlnet_conditioning_scale": [0.4, 0.9, 0.9, 0.5],
    "num_inference_steps": 60,
    "num_images_per_prompt": 2,
    "ip_adapter_scale": 0.3,
    'lora_scale': 1.2
}


class ImageGenerator:
    def __init__(self, config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipe = None
        self.detectors = {}

        self._load_pipeline()
        self._load_detectors()

    def _load_pipeline(self):
        """Загрузка SD, VAE, ControlNet, IP-Adapter и LoRA."""
        print(">>> Инициализация Pipeline...")
        cache_dir = self.config['CACHE_DIR']
        dtype = self.config['dtype']

        controlnets = []
        if self.config['controlnets']:
            print("Загрузка ControlNet моделей...")
            for cn_type in self.config['controlnets']:
                model_id = CONTROLNET_MODELS.get(cn_type)
                if model_id:
                    try:
                        cn = ControlNetModel.from_pretrained(
                            model_id, cache_dir=cache_dir, torch_dtype=dtype
                        )
                        controlnets.append(cn)
                        print(f"-> OK: {cn_type}")
                    except Exception as e:
                        print(f"-> Error {cn_type}: {e}")

        vae = None
        if self.config.get('vae'):
            print(f"Загрузка VAE: {self.config['vae']}")
            try:
                vae = AutoencoderKL.from_pretrained(
                    self.config['vae'], cache_dir=cache_dir, torch_dtype=dtype
                )
            except Exception as e:
                print(f"Error VAE: {e}")

        print(f"Загрузка SD: {self.config['model']}")
        try:
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.config['model'],
                controlnet=controlnets,
                vae=vae,
                torch_dtype=dtype,
                cache_dir=cache_dir,
                safety_checker=None
            )
        except Exception as e:
            raise RuntimeError(f"Не удалось загрузить модель: {e}")

        if self.config.get('ip-adapter'):
            print("Загрузка IP-Adapter...")
            try:
                self.pipe.load_ip_adapter(
                    self.config['ip-adapter'][0],
                    subfolder=self.config['ip-adapter'][1],
                    weight_name=self.config['ip-adapter'][2],
                    cache_dir=cache_dir
                )
            except Exception as e:
                print(f"Error IP-Adapter: {e}")

        if self.config.get('LORA_PATH') and os.path.exists(self.config['LORA_PATH']):
            print(f"Загрузка LoRA: {self.config['LORA_PATH']}")
            self.pipe.load_lora_weights(self.config['LORA_PATH'])
            self.pipe.fuse_lora(lora_scale=self.config['lora_scale'])

        self.pipe.enable_model_cpu_offload()
        print(">>> Pipeline готов.\n")

    def _load_detectors(self):
        print(">>> Загрузка детекторов...")
        for cn_type in self.config['controlnets']:
            if cn_type in self.detectors:
                continue

            print(f"Инициализация детектора для: {cn_type}")
            try:
                if cn_type == "canny":
                    self.detectors[cn_type] = CannyDetector()

                elif cn_type == "seg":
                    detector = SamDetector.from_pretrained(
                        "ybelkada/segment-anything",
                        subfolder="checkpoints"
                    )

                    try:
                        if hasattr(detector, "mask_generator"):
                            detector.mask_generator.predictor.model.to(self.device)
                        elif hasattr(detector, "sam"):
                            detector.sam.to(self.device)
                    except Exception as e:
                        print(f"Warning: Не удалось переместить SAM на GPU: {e}")

                    self.detectors[cn_type] = detector

                else:
                    detector_cls = DETECTOR_CLASSES.get(cn_type)
                    path = "lllyasviel/Annotators"
                    if detector_cls:
                        self.detectors[cn_type] = detector_cls.from_pretrained(path).to(self.device)

            except Exception as e:
                print(f"Ошибка загрузки детектора {cn_type}: {e}")

    # В классе ImageGenerator - исправляем размеры
    def _preprocess_image(self, image_path):
        """Обработка исходного изображения детекторами."""
        if isinstance(image_path, str):
            target_image = load_image(image_path)
        else:
            target_image = image_path

        # Фиксированный размер 1024x640
        target_image = target_image.resize((1024, 640))

        condition_images = []
        for cn_type in self.config['controlnets']:
            detector = self.detectors.get(cn_type)
            if not detector:
                print(f"Warning: Нет детектора для {cn_type}")
                continue

            print(f"Обработка изображения: {cn_type}...")
            if cn_type == "canny":
                processed = detector(target_image, detect_resolution=1024, image_resolution=1024)
            else:
                processed = detector(target_image, image_resolution=1024)

            condition_images.append(processed)

        return target_image, condition_images

    def generate(self, style_image_path, source_image_path):
        target_image, condition_images = self._preprocess_image(source_image_path)
        style_image = load_image(style_image_path).resize((1024, 640))

        self.pipe.set_ip_adapter_scale(self.config['ip_adapter_scale'])

        print(f"\n--- Генерация ---")
        print(f"Prompt: {self.config['prompt'][:50]}...")
        print(f"Style: {self.config.get('style_name', 'Unknown')}")

        result = self.pipe(
            prompt=self.config['prompt'],
            negative_prompt=self.config['negative_prompt'],
            height=640,  # Фиксированная высота
            width=1024,  # Фиксированная ширина
            ip_adapter_image=style_image,
            image=condition_images,
            guidance_scale=self.config['guidance_scale'],
            controlnet_conditioning_scale=self.config['controlnet_conditioning_scale'],
            num_inference_steps=self.config['num_inference_steps'],
            num_images_per_prompt=self.config['num_images_per_prompt']
        )

        images = result.images

        grid = make_image_grid([style_image, target_image] + images, rows=1, cols=2 + len(images))

        return images, grid


# Глобальные переменные для пайплайнов
controlnet_generator = None

# Добавляем имена стилей в конфиги
RICKMORTY_CONFIG_WITH_STYLE = RICKMORTY_CONFIG.copy()
RICKMORTY_CONFIG_WITH_STYLE['style_name'] = "Rick and Morty"
RICKMORTY_CONFIG_WITH_STYLE['IMAGE_SIZE'] = 1024  # Обновляем размер

GHIBLI_CONFIG_WITH_STYLE = GHIBLI_CONFIG.copy()
GHIBLI_CONFIG_WITH_STYLE['style_name'] = "Studio Ghibli"
GHIBLI_CONFIG_WITH_STYLE['IMAGE_SIZE'] = 1024  # Обновляем размер


def load_controlnet_model(style_choice):
    """Загрузка ControlNet модели с выбранным стилем"""
    global controlnet_generator
    try:
        if style_choice == "rick_morty":
            config = RICKMORTY_CONFIG_WITH_STYLE
            style_name = "Rick and Morty"
        else:
            config = GHIBLI_CONFIG_WITH_STYLE
            style_name = "Studio Ghibli"

        controlnet_generator = ImageGenerator(config)
        return f"ControlNet модель загружена ({style_name} стиль)"
    except Exception as e:
        return f"Ошибка загрузки ControlNet: {e}"


def unload_models():
    """Выгрузка всех моделей из памяти"""
    global controlnet_generator

    models_unloaded = []

    if controlnet_generator is not None:
        controlnet_generator = None
        models_unloaded.append("controlnet")

    # Очистка памяти
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return f"Выгружены модели: {', '.join(models_unloaded)}" if models_unloaded else "Нет моделей для выгрузки"


def controlnet_generate(style_image, source_image, style_choice):
    """Генерация с использованием ControlNet"""
    global controlnet_generator

    # Перезагружаем модель если нужно или если стиль изменился
    if controlnet_generator is None:
        load_status = load_controlnet_model(style_choice)
        if "Ошибка" in load_status:
            return None, load_status

    # Выбор конфига в зависимости от стиля
    if style_choice == "rick_morty":
        config = RICKMORTY_CONFIG_WITH_STYLE
    else:
        config = GHIBLI_CONFIG_WITH_STYLE

    # Если генератор уже существует, но с другим стилем - пересоздаем
    current_style = controlnet_generator.config.get('style_name', '')
    target_style = "Rick and Morty" if style_choice == "rick_morty" else "Studio Ghibli"

    if current_style != target_style:
        print(f"Смена стиля: {current_style} -> {target_style}")
        controlnet_generator = ImageGenerator(config)

    try:
        images, grid = controlnet_generator.generate(style_image, source_image)
        return grid, f"Генерация завершена! Стиль: {target_style}"
    except Exception as e:
        return None, f"Ошибка генерации: {e}"


# Создаем Gradio приложение
with gr.Blocks(title="Style Transfer WebUI") as demo:
    gr.Markdown("# 🎨 Style Transfer with ControlNet")

    # Главная страница
    with gr.Tab("Генерация"):
        gr.Markdown("""
        ## Преобразование стиля изображений

        **Как использовать:**
        1. Выберите стиль (Rick and Morty или Studio Ghibli)
        2. Загрузите стилевое изображение (reference image)
        3. Загрузите исходное изображение для преобразования
        4. Нажмите "Сгенерировать"

        **Фиксированные параметры:**
        - Размер изображения: 1024×640
        - Промпты и негативные промпты зафиксированы для каждого стиля
        - Параметры генерации оптимизированы для каждого стиля
        """)

        with gr.Row():
            with gr.Column():
                # Выбор стиля
                style_choice = gr.Radio(
                    choices=[
                        ("rick_morty", "🎨 Rick and Morty Style"),
                        ("ghibli", "🌿 Studio Ghibli Style")
                    ],
                    label="Выберите стиль",
                    value="rick_morty",
                    info="Стиль для генерации изображения"
                )

                # Загрузка изображений
                style_image = gr.Image(
                    sources="upload",
                    type="filepath",
                    label="Стилевое изображение",
                    height=200
                )

                source_image = gr.Image(
                    sources="upload",
                    type="filepath",
                    label="Исходное изображение",
                    height=200
                )

                generate_btn = gr.Button("🎨 Сгенерировать", variant="primary", size="lg")

                # Статус
                status_output = gr.Textbox(
                    label="Статус",
                    interactive=False,
                    placeholder="Здесь будет отображаться статус операции..."
                )

            with gr.Column():
                # Результат
                output_image = gr.Image(
                    label="Результат преобразования",
                    height=640
                )

                gr.Markdown("""
                **Легенда результата:**
                - Первое изображение: Стилевое изображение
                - Второе изображение: Исходное изображение  
                - Последующие изображения: Результаты генерации
                """)

        # Обработчики событий
        generate_btn.click(
            fn=controlnet_generate,
            inputs=[style_image, source_image, style_choice],
            outputs=[output_image, status_output]
        )

        # Автоматическая загрузка модели при изменении стиля
        style_choice.change(
            fn=load_controlnet_model,
            inputs=[style_choice],
            outputs=[status_output]
        )

    # Информационная вкладка
    with gr.Tab("Информация"):
        gr.Markdown("""
        ## Информация о стилях

        ### 🎨 Rick and Morty Style
        **Характеристики:**
        - Яркие насыщенные цвета
        - Жирные контуры
        - Угловатые черты лица
        - Простые геометрические формы
        - Ограниченная цветовая палитра
        - Видимые мазки кисти

        **Идеально для:** креативных, психоделических изображений с чувством юмора

        ### 🌿 Studio Ghibli Style  
        **Характеристики:**
        - Мягкие акварельные фоны
        - Выразительные персонажи
        - Естественное освещение
        - Яркие приглушенные цвета
        - Ручная рисовка
        - Кинематографическая композиция

        **Идеально для:** волшебных, фантазийных сцен с мечтательной атмосферой

        ---

        **Технические детали:**
        - Размер выходного изображения: 1024×640 пикселей
        - Используется ControlNet с IP-Adapter
        - Поддержка нескольких ControlNet моделей (Canny, Depth, OpenPose, Segmentation)
        - Оптимизированные параметры для каждого стиля
        """)

    # Обработчик выгрузки при закрытии
    demo.unload(fn=unload_models)

if __name__ == "__main__":
    demo.launch(share=True)