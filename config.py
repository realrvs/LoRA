import os
from pathlib import Path

class Config:
    # Пути
    BASE_PATH = Path(__file__).parent
    DATA_PATH = BASE_PATH / "data" / "sample_data.json"
    OUTPUT_DIR = BASE_PATH / "outputs"
    MODEL_SAVE_PATH = OUTPUT_DIR / "llama3-lora-final"
    
    # Создаём папку для выходных файлов
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    
    # Параметры модели
    BASE_MODEL_NAME = "unsloth/llama-3-8b-bnb-4bit"  # 4-bit версия для экономии памяти
    # Альтернативы: "meta-llama/Meta-Llama-3-8B" (требует запроса доступа на HuggingFace)
    
    # Параметры LoRA
    LORA_R = 16                    # Ранг LoRA
    LORA_ALPHA = 32                # Коэффициент масштабирования
    LORA_DROPOUT = 0.05            # Dropout в LoRA
    LORA_TARGET_MODULES = [        # Целевые модули для LoRA
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
    
    # Параметры обучения
    BATCH_SIZE = 4                 # Batch size на устройство
    GRADIENT_ACCUMULATION_STEPS = 4  # Эффективный batch size = 4 * 4 = 16
    LEARNING_RATE = 2e-4
    NUM_EPOCHS = 3
    MAX_SEQ_LENGTH = 512           # Максимальная длина последовательности
    WARMUP_RATIO = 0.03
    WEIGHT_DECAY = 0.01
    LOGGING_STEPS = 10
    SAVE_STEPS = 100
    EVAL_STEPS = 50
    
    # 4-bit квантование
    USE_4BIT = True
    BNB_4BIT_COMPUTE_DTYPE = "float16"
    BNB_4BIT_QUANT_TYPE = "nf4"
    
    # Другое
    USE_WANDB = False              # Включить логирование в Weights & Biases
    SEED = 42