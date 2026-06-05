import json
from typing import Dict, List
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from config import Config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_and_prepare_data(file_path: str) -> List[Dict]:
    """Загрузка данных из JSON файла"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    logger.info(f"Загружено {len(data)} примеров")
    return data


def format_instruction_sample(sample: Dict) -> str:
    """Форматирование примера для обучения"""
    instruction = sample.get('instruction', '')
    input_text = sample.get('input', '')
    output = sample.get('output', '')
    
    if input_text:
        formatted = f"<|user|>\n{instruction}\n\n{input_text}<|end|>\n<|assistant|>\n{output}<|end|>"
    else:
        formatted = f"<|user|>\n{instruction}<|end|>\n<|assistant|>\n{output}<|end|>"
    
    return formatted


def tokenize_function(examples, tokenizer, max_length: int = 512):
    """Токенизация датасета"""
    texts = [format_instruction_sample(sample) for sample in examples["raw"]]
    
    tokenized = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors=None
    )
    
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def create_dataset(data_path: str, tokenizer, max_length: int = 512) -> DatasetDict:
    """Создание датасета для обучения"""
    
    # Загружаем данные
    raw_data = load_and_prepare_data(data_path)
    
    # Создаём датасет HuggingFace
    dataset = Dataset.from_list([{"raw": sample} for sample in raw_data])
    
    # Применяем токенизацию
    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=["raw"]
    )
    
    # Разделяем на train (80%) и eval (20%)
    split_dataset = tokenized_dataset.train_test_split(test_size=0.2, seed=Config.SEED)
    
    return DatasetDict({
        "train": split_dataset["train"],
        "eval": split_dataset["test"]
    })


def main():
    """Тестовый запуск подготовки данных"""
    from transformers import AutoTokenizer
    
    logger.info("Загрузка токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(
        Config.BASE_MODEL_NAME,
        trust_remote_code=True
    )
    
    # Добавляем специальные токены если их нет
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    logger.info("Создание датасета...")
    dataset = create_dataset(Config.DATA_PATH, tokenizer, Config.MAX_SEQ_LENGTH)
    
    logger.info(f"Размер train: {len(dataset['train'])}")
    logger.info(f"Размер eval: {len(dataset['eval'])}")
    logger.info("Подготовка данных завершена!")


if __name__ == "__main__":
    main()