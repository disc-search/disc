from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import tiktoken

from ..utils import AbstractLogged
from ..headers import CompletionModel, LLMResponse

class HFCompletionModel(CompletionModel):
    def __init__(self, model_name: str, device: Optional[str] = None):
        """
        Initialize the Hugging Face pipeline-based model for text completion.

        :param model_name: Name of the Hugging Face model to load.
        :param device: Device to load the model on ('cpu', 'cuda', or 'cuda:<device_id>').
                       Defaults to the best available device.
        """
        super().__init__(model_name)
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Loading model '{model_name}' on device: {self.device}")

        # Initialize pipeline
        self.pipeline = pipeline(
            "text-generation",
            model=model_name,
            device_map="auto" if "cuda" in self.device else None,
            model_kwargs={"torch_dtype": torch.bfloat16 if "cuda" in self.device else torch.float32},
        )

        # Initialize tokenizer
        self.tokenizer = self.pipeline.tokenizer

    def _generate_request(
        self,
        input_data: str,
        temperature: float,
        num_comps: int,
        max_tokens: Optional[int] = None,
        stop_strs: Optional[List[str]] = None
    ) -> List[LLMResponse]:
        assert self.tokenizer is not None, "Tokenizer is not initialized"

        # Calculate prompt tokens
        prompt_tokens = self.tokenizer.encode(input_data, add_special_tokens=False)
        input_tokens = len(prompt_tokens)

        # if max tokens is not provided, default to 8192
        max_tokens = max_tokens or 8192
        gen_kwargs = {
            "num_return_sequences": num_comps,
            "do_sample": temperature > 0.0,
            "temperature": temperature if temperature > 0.0 else 1.0,
            "max_length": max_tokens,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        # Generate responses
        outputs = self.pipeline(input_data, **gen_kwargs)
        assert outputs is not None, "Pipeline did not return any outputs"

        responses = []
        for output in outputs:
            generated_text = output.get("generated_text", "") # type: ignore
            completion = generated_text[len(input_data):].strip()

            # Apply stop strings if provided
            if stop_strs:
                for stop_str in stop_strs:
                    stop_pos = completion.find(stop_str)
                    if stop_pos != -1:
                        completion = completion[:stop_pos].strip()
                        break

            # Calculate output tokens
            completion_tokens = self.tokenizer.encode(completion, add_special_tokens=False)
            output_tokens = len(completion_tokens)

            # Record the response
            responses.append(
                LLMResponse(
                    content=completion,
                    logprob=0.0,  # Pipeline doesn't provide logprobs
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )

            # Update statistics
            self.add_request(input_tokens, output_tokens)

        return responses


class Llama_31_8B(HFCompletionModel):
    def __init__(self):
        super().__init__("meta-llama/Llama-3.1-8B")

class Mistral7Bv03(HFCompletionModel):
    def __init__(self):
        super().__init__("mistralai/Mistral-7B-v0.3")

class DeepSeek_R1_Distill_Llama_8B(HFCompletionModel):
    def __init__(self):
        super().__init__("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")

class Qwen25_7B(HFCompletionModel):
    def __init__(self):
        super().__init__("Qwen/Qwen2.5-7B")

