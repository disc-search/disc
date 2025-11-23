'''
Based on https://github.com/RLHFlow/RLHF-Reward-Modeling/blob/main/math-rm/orm_evaluate.py 
'''
from ...headers import AbstractLogged

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

class MathORM(AbstractLogged):

    def __init__(self, model_path: str):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).eval().to("cuda")

        # Encode the '+' and '-' tokens for scoring
        self.plus_tag_id = self.tokenizer.encode('+')[-1]
        self.minus_tag_id = self.tokenizer.encode('-')[-1]
        self.candidate_tokens = [self.plus_tag_id, self.minus_tag_id]



    def calculate_orm_score(self, prompt, answer) -> float:
        """
        Calculates the Outcome Reward Model (ORM) score for a given prompt and answer.

        Args:
            prompt (str): The input prompt/question.
            answer (str): The candidate answer to score.
            model (AutoModelForCausalLM): Preloaded reward model.
            tokenizer (AutoTokenizer): Preloaded tokenizer for the reward model.
            device (str): The device to perform computation (e.g., 'cuda' or 'cpu').

        Returns:
            float: Probability score indicating how favorable the answer is according to the ORM.
        """
        
        # detect cuda
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Prepare the conversation input
        conversation = [
            {"content": f"{prompt} {answer}", "role": "user"},
            {"content": "+", "role": "assistant"}  # Assistant's expected positive response
        ]
        start_time = time.time()
        # Tokenize the input with the appropriate chat template
        input_ids = self.tokenizer.apply_chat_template(conversation, return_tensors="pt").to(device)
        
        # Log the time taken for tokenization
        self.logger.debug(f"Tokenization time: {time.time() - start_time:.4f} seconds")
        start_time = time.time()
        

        # Perform inference to get logits
        with torch.no_grad():
            logits = self.model(input_ids).logits[:, -3, self.candidate_tokens]  # Focus on the specific token position
            probabilities = torch.softmax(logits, dim=-1)[:, 0]  # Probability of the '+' token

        # Log the time taken for inference
        self.logger.debug(f"Inference time: {time.time() - start_time:.4f} seconds")

        # Convert the score to a Python float
        score = probabilities[0].item()
        return score

# Example usage:
if __name__ == "__main__":
    # Load model and tokenizer (replace with your model path)
    model_path = "RLHFlow/Llama3.1-8B-ORM-Deepseek-Data"
    orm = MathORM(model_path)

    # Test prompt and answer
    prompt = "What is the derivative of x^2?"
    answer = "2x"

    # Calculate the ORM score
    score = orm.calculate_orm_score(prompt, answer)
    print(f"ORM Score for the answer {answer}: {score:.4f}")

    # New answer
    new_answer = "x^2"
    new_score = orm.calculate_orm_score(prompt, new_answer)
    print(f"ORM Score for the answer {new_answer}: {new_score:.4f}")
    
