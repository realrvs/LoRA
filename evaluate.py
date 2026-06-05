import torch
from transformers import AutoTokenizer
from peft import PeftModel, PeftConfig
from datasets import load_dataset
from config import Config
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_perplexity(model, tokenizer, text: str) -> float:
    """Вычисление perplexity для заданного текста"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
    
    return torch.exp(loss).item()


def evaluate_on_test_set(model, tokenizer, test_dataset):
    """Оценка модели на тестовом наборе"""
    
    results = []
    total_loss = 0
    
    for i, example in enumerate(test_dataset):
        instruction = example.get('instruction', '')
        expected_output = example.get('output', '')
        
        # Форматируем полный текст
        full_text = f"<|user|>\n{instruction}<|end|>\n<|assistant|>\n{expected_output}<|end|>"
        
        try:
            perplexity = compute_perplexity(model, tokenizer, full_text)
            total_loss += perplexity
            results.append({
                "instruction": instruction[:50] + "...",
                "perplexity": perplexity
            })
        except Exception as e:
            logger.error(f"Ошибка на примере {i}: {e}")
    
    avg_perplexity = total_loss / len(test_dataset) if test_dataset else 0
    
    return {
        "average_perplexity": avg_perplexity,
        "num_samples": len(test_dataset),
        "detailed": results
    }


def main():
    """Основная функция оценки"""
    
    # Загрузка fine-tuned модели
    logger.info("Загрузка fine-tuned модели...")
    
    config = PeftConfig.from_pretrained(Config.MODEL_SAVE_PATH)
    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name_or_path,
        device_map="auto",
        torch_dtype=torch.float16
    )
    
    model = PeftModel.from_pretrained(base_model, Config.MODEL_SAVE_PATH)
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_SAVE_PATH)
    
    # Загрузка тестовых данных
    from data.prepare_dataset import load_and_prepare_data
    test_data = load_and_prepare_data(Config.DATA_PATH)
    
    # Оценка
    logger.info("Оценка модели на тестовых данных...")
    results = evaluate_on_test_set(model, tokenizer, test_data)
    
    # Вывод результатов
    print("\n" + "=" * 50)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 50)
    print(f"Средняя perplexity: {results['average_perplexity']:.4f}")
    print(f"Количество примеров: {results['num_samples']}")
    
    # Сохранение результатов
    with open(Config.OUTPUT_DIR / "evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("Оценка завершена!")


if __name__ == "__main__":
    main()