from enum import Enum
from .hugging_face import Llama_31_8B, Mistral7Bv03, DeepSeek_R1_Distill_Llama_8B, Qwen25_7B
from .open_ai import GPT35, GPT4o, GPT4oMini

STRING_TO_MODEL = {
    "Llama-3.1-8B": Llama_31_8B,
    "gpt-3.5-turbo": GPT35,
    "gpt-4o": GPT4o,
    "gpt-4o-mini": GPT4oMini,
    "Mistral-7B-v0.3": Mistral7Bv03,
    "DeepSeek-R1-Distill-Llama-8B": DeepSeek_R1_Distill_Llama_8B,
    "Qwen-2.5-7B": Qwen25_7B,  
}