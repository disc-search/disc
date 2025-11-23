from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import RLOOTrainer, RLOOConfig
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding
import torch.nn as nn

# Load the MATH dataset
def load_math_dataset():
    dataset = load_dataset("hendrycks/competition_math")
    problems = dataset["train"]["problem"]
    solutions = dataset["train"]["solution"]
    return [{"input": problem, "output": solution} for problem, solution in zip(problems, solutions)]

# Define the reward function
def reward_fn(outputs, references):
    """
    Reward function based on direct comparison.
    Args:
        outputs (list): Model-generated answers.
        references (list): Ground-truth answers.
    Returns:
        List of rewards (1.0 for correct, 0.0 for incorrect).
    """
    rewards = []
    for output, reference in zip(outputs, references):
        # Strip whitespace and compare
        if output.strip() == reference.strip():
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards

# Initialize the base model and tokenizer
base_model_name = "meta-llama/Llama-3.1-8B"
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
policy_model = AutoModelForCausalLM.from_pretrained(base_model_name)

# Initialize the reference model and reward model
ref_model = AutoModelForCausalLM.from_pretrained(base_model_name)
reward_model = AutoModelForCausalLM.from_pretrained(base_model_name)  # Placeholder for an actual reward model

# Preprocess the dataset
data = load_math_dataset()
train_data = data[:7000]  # Training subset
eval_data = data[7000:7500]  # Evaluation subset

# Create a DataLoader with a DataCollator
collator = DataCollatorWithPadding(tokenizer)
train_dataloader = DataLoader(train_data, batch_size=4, shuffle=True, collate_fn=collator)
eval_dataloader = DataLoader(eval_data, batch_size=4, shuffle=False, collate_fn=collator)

# Define RLOO configuration
rloo_config = RLOOConfig(
    learning_rate=3e-6,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=1,
    total_episodes=10000,
    num_train_epochs=3,
    logging_steps=10,
    output_dir="./fine_tuned_llama_math"
)

# Initialize the RLOO Trainer
trainer = RLOOTrainer(
    config=rloo_config,
    processing_class=tokenizer,
    policy=policy_model,
    ref_policy=ref_model,
    reward_model=reward_model,
    train_dataset=train_data,
    eval_dataset=eval_data,
    data_collator=collator
)

# Fine-tune the model
trainer.train()

# Save the fine-tuned model
policy_model.save_pretrained("./fine_tuned_llama_math")
tokenizer.save_pretrained("./fine_tuned_llama_math")

print("Model fine-tuning completed and saved.")
