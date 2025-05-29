# train_grpo.py
import re

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

def extract_answer_gsm8k(text):
    match = re.search(r"####\s*(-?\d+)", text)
    return match.group(1) if match else None

def extract_answer_completion(text):
    match = re.search(r"<answer>(.*?)</answer>", text)
    return match.group(1) if match else None

def reward_fn(completions, **kwargs):
    answers = kwargs.get("answer", [])
    rewards = []
    # print(completions)
    for sample, reference in zip(completions, answers):
        pred_answer = extract_answer_completion(sample)
        true_answer = extract_answer_gsm8k(reference)
        print(f"Predicted: {pred_answer}, True: {true_answer}", end=" Reward: ")

        if pred_answer is None:
            rewards.append(0.0)  # invelid format
            print(0.0)
        elif pred_answer == true_answer:
            rewards.append(1.0)  # correct answer
            print(1.0)
        else:
            rewards.append(0.1)  # incorrect answer
            print(0.1)
    return rewards

def preprocess(sample):
    question = sample["question"]
    return {
        "prompt": f"Solve the following problem step by step. Then write your final answer inside <answer>...</answer> tags.\n\n{question}"
    }

dataset = load_dataset("gsm8k", "main", split="train")
processed_dataset = dataset.map(preprocess)

training_args = GRPOConfig(
    output_dir="Qwen2-0.5B-GRPO", 
    logging_steps=10,
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2-0.5B-Instruct",
    reward_funcs=reward_fn,
    args=training_args,
    train_dataset=processed_dataset,
)
trainer.train()