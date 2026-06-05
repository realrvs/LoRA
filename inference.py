import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config import Config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_finetuned_model():
    """Загрузка fine-tuned модели"""
    
    # Загружаем базовую модель
    logger.info(f"Загрузка базовой модели: {Config.BASE_MODEL_NAME}")
    base_model = AutoModelForCausalLM.from_pretrained(
        Config.BASE_MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    # Загружаем LoRA веса
    logger.info(f"Загрузка LoRA весов из {Config.MODEL_SAVE_PATH}")
    model = PeftModel.from_pretrained(base_model, Config.MODEL_SAVE_PATH)
    
    # Загружаем токенизатор
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_SAVE_PATH)
    
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    """Генерация ответа модели"""
    
    # Форматирование промпта
    formatted_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
    
    # Токенизация
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    # Генерация
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.95,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Декодирование
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Извлекаем только часть после <|assistant|>
    if "<|assistant|>" in response:
        response = response.split("<|assistant|>")[-1].strip()
    
    return response


def interactive_test():
    """Интерактивное тестирование модели"""
    
    logger.info("Загрузка fine-tuned модели...")
    model, tokenizer = load_finetuned_model()
    logger.info("Модель загружена. Введите 'exit' для выхода.")
    
    print("\n" + "=" * 50)
    print("Чат-бот на базе Llama 3 (fine-tuned)")
    print("=" * 50 + "\n")
    
    while True:
        user_input = input("Вы: ")
        if user_input.lower() in ["exit", "quit", "q"]:
            break
        
        response = generate_response(model, tokenizer, user_input)
        print(f"Бот: {response}\n")


def test_sample_questions():
    """Тестирование на примерах из датасета"""
    
    logger.info("Загрузка модели для тестирования...")
    model, tokenizer = load_finetuned_model()
    
    test_questions = [
        "Реши уравнение: 2x + 5 = 15",
        "Что такое падежи в русском языке?",
        "Как найти площадь прямоугольника?",
        "Что такое фотосинтез?"
    ]
    
    print("\n" + "=" * 50)
    print("ТЕСТИРОВАНИЕ НА ПРИМЕРАХ")
    print("=" * 50 + "\n")
    
    for question in test_questions:
        print(f"Вопрос: {question}")
        response = generate_response(model, tokenizer, question)
        print(f"Ответ: {response}\n")
        print("-" * 50 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["interactive", "test"], default="test")
    args = parser.parse_args()
    
    if args.mode == "interactive":
        interactive_test()
    else:
        test_sample_questions()