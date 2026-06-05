import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from trl import SFTTrainer
from datasets import DatasetDict
import logging
from config import Config
from data.prepare_dataset import create_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_model_and_tokenizer():
    """Инициализация модели и токенизатора с 4-bit квантованием"""
    
    # Конфигурация 4-bit квантования
    bnb_config = None
    if Config.USE_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type=Config.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_use_double_quant=True
        )
        logger.info("Используется 4-bit квантование")
    
    # Загрузка модели
    logger.info(f"Загрузка модели: {Config.BASE_MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        Config.BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
    
    # Загрузка токенизатора
    tokenizer = AutoTokenizer.from_pretrained(
        Config.BASE_MODEL_NAME,
        trust_remote_code=True
    )
    
    # Настройка токенизатора
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    return model, tokenizer


def setup_lora_model(model):
    """Применение LoRA к модели"""
    
    # Подготовка модели для k-bit обучения
    if Config.USE_4BIT:
        model = prepare_model_for_kbit_training(model)
    
    # Конфигурация LoRA
    lora_config = LoraConfig(
        r=Config.LORA_R,
        lora_alpha=Config.LORA_ALPHA,
        target_modules=Config.LORA_TARGET_MODULES,
        lora_dropout=Config.LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    logger.info(f"LoRA конфигурация: r={Config.LORA_R}, alpha={Config.LORA_ALPHA}")
    logger.info(f"Target modules: {Config.LORA_TARGET_MODULES}")
    
    # Применяем LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


def train():
    """Основной цикл обучения"""
    
    logger.info("=" * 50)
    logger.info("НАЧАЛО FINE-TUNING Llama 3 с LoRA")
    logger.info("=" * 50)
    
    # 1. Загрузка модели и токенизатора
    model, tokenizer = setup_model_and_tokenizer()
    
    # 2. Применение LoRA
    model = setup_lora_model(model)
    
    # 3. Подготовка датасета
    logger.info("Подготовка датасета...")
    dataset = create_dataset(Config.DATA_PATH, tokenizer, Config.MAX_SEQ_LENGTH)
    
    # 4. Настройка аргументов обучения
    training_args = TrainingArguments(
        output_dir=str(Config.OUTPUT_DIR),
        num_train_epochs=Config.NUM_EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=Config.GRADIENT_ACCUMULATION_STEPS,
        warmup_ratio=Config.WARMUP_RATIO,
        learning_rate=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
        logging_steps=Config.LOGGING_STEPS,
        save_steps=Config.SAVE_STEPS,
        eval_steps=Config.EVAL_STEPS,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="wandb" if Config.USE_WANDB else "none",
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        seed=Config.SEED
    )
    
    # 5. Создание SFTTrainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        tokenizer=tokenizer,
        max_seq_length=Config.MAX_SEQ_LENGTH,
        packing=False,
    )
    
    # 6. Запуск обучения
    logger.info("Запуск обучения...")
    trainer.train()
    
    # 7. Сохранение модели
    logger.info(f"Сохранение модели в {Config.MODEL_SAVE_PATH}")
    model.save_pretrained(Config.MODEL_SAVE_PATH)
    tokenizer.save_pretrained(Config.MODEL_SAVE_PATH)
    
    # 8. Сохранение метрик
    if trainer.state.log_history:
        with open(Config.OUTPUT_DIR / "training_metrics.json", "w") as f:
            import json
            json.dump(trainer.state.log_history, f, indent=2)
    
    logger.info("Обучение завершено!")
    return trainer


if __name__ == "__main__":
    train()