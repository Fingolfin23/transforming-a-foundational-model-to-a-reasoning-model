import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM, GenerationConfig
from transformers import BitsAndBytesConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig, get_peft_model
import os
import math
from math_verify import parse, LatexExtractionConfig, ExprExtractionConfig, verify

latex_config = LatexExtractionConfig(boxed_match_priority=0)
expr_config = ExprExtractionConfig()
extraction_config=(expr_config, latex_config)

model_name = "Qwen/Qwen2.5-Math-1.5B"
reward_model_name = "nvidia/AceMath-7B-RM"

data_name = "zwhe99/DeepMath-103K"
num_generations_per_prompt = 8

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
reward_model = AutoModelForSequenceClassification.from_pretrained(
    reward_model_name,
    num_labels=1,
    device_map="auto",
    trust_remote_code=True,
    quantization_config=quantization_config,
).eval()

if reward_tokenizer.pad_token is None:
    reward_tokenizer.pad_token = reward_tokenizer.eos_token
    reward_tokenizer.padding_side = "right"

if reward_tokenizer.pad_token_id is not None:
    reward_model.config.pad_token_id = reward_tokenizer.pad_token_id

reward_model.eval()

def shaped_reward_fn(prompts, completions, **kwargs):
    ground_truths = kwargs.get("final_answer", [])
    rewards = []
    alpha = 0.5
    sigmoid = lambda x: 1 / (1 + math.exp(-x))

    # r_m
    rm_input_strings = []
    for prompt_str, completion in zip(prompts, completions):
        clean_completion = completion.replace("<|endoftext|>", "").strip()
        full_conversation_str = prompt_str + clean_completion + reward_tokenizer.eos_token
        rm_input_strings.append(full_conversation_str)

    rm_inputs = reward_tokenizer(
        rm_input_strings,
        return_tensors="pt",
        padding=True,
    ).to(reward_model.device)

    with torch.no_grad():
        outputs = reward_model(**rm_inputs)
        rm_scores = outputs.logits.squeeze(-1)

    #r_v
    for i, (completion, ground_truth) in enumerate(zip(completions, ground_truths)):

        # r_v
        true_answer = parse("$"+ground_truth+"$", extraction_config)
        pred_answer = parse(completion, extraction_config)
        is_correct = verify(true_answer, pred_answer)
        rule_reward = 1.0 if is_correct else 0.0

        # r_m
        rm_score = rm_scores[i].item()
        if not math.isfinite(rm_score):
            rm_score = 0.0

        # combine r_v, r_m
        final_reward = sigmoid(alpha * rm_score) + (rule_reward - 1.0)
        rewards.append(torch.tensor(final_reward, device=reward_model.device))

        # print(f"Pred: {pred_answer}, True: {true_answer} -> r_v={rule_reward:.1f}, r_m={rm_score:.2f} -> Final Reward={final_reward:.2f}")

    return rewards

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    reward_tokenizer.padding_side = "right"

if tokenizer.pad_token_id is not None:
    reward_model.config.pad_token_id = tokenizer.pad_token_id

def preprocess(sample):
    question = sample["question"]

    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user", "content": question}
    ]

    prompt_for_generation = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    return {"prompt": prompt_for_generation}


dataset = load_dataset(data_name, split="train[:80%]")
difficulty_level = 4.5
filtered_dataset = dataset.filter(lambda example: example['difficulty'] <= difficulty_level)
print(len(filtered_dataset))
processed_dataset = filtered_dataset.map(preprocess)

training_args = GRPOConfig(
    output_dir=output_dir,
    save_strategy="steps",
    save_steps=20,
    save_total_limit=3,
    logging_steps=10,
    log_completions=True,
    num_completions_to_print=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    num_generations=num_generations_per_prompt,
    bf16=True,
    report_to="wandb",
    max_completion_length=1024,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False}
)

rank = 2
lora_config = LoraConfig(
    r=rank,
    lora_alpha=rank*2,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
)

model = get_peft_model(model, lora_config)

trainer = GRPOTrainer(
    model=model,
    args=training_args,
    train_dataset=processed_dataset,
    reward_funcs=shaped_reward_fn,
)

print("--- Checking Trainable Parameters ---")
trainer.model.print_trainable_parameters()
print("------------------------------------")
trainer.train()

model_save_path_on_drive = '/content/drive/MyDrive/NLP_Praktikum/Qwen2.5_Math_1.5B/final'

os.makedirs(model_save_path_on_drive, exist_ok=True)
model.save_pretrained(model_save_path_on_drive)
tokenizer.save_pretrained(model_save_path_on_drive)