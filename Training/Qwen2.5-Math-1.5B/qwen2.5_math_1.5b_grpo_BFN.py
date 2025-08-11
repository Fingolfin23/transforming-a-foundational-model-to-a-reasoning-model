import torch
import regex
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig, get_peft_model
import os
from math_verify import parse, LatexExtractionConfig, ExprExtractionConfig, verify

latex_config = LatexExtractionConfig(boxed_match_priority=0)
expr_config = ExprExtractionConfig()
extraction_config=(expr_config, latex_config)

model_name = "Qwen/Qwen2.5-Math-1.5B"
data_name = "zwhe99/DeepMath-103K"
output_dir = "/content/drive/MyDrive/NLP_Praktikum/Qwen2.5_Math_1.5B_fn"

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def extract_boxed_string(text):
    pattern = r"""
    \\boxed{
        (?P<content>         # named group 'content'
            (?:              # non-capturing group
                [^{}]+       # anything except braces
                |            # OR
                { (?&content) }  # recursive group inside braces
            )*
        )
    }
    """

    m = regex.search(pattern, text, regex.VERBOSE)
    return m.group(1) if m else None


def reward_fn(completions, **kwargs):
    ground_truths = kwargs.get("final_answer", [])
    rewards = []

    for completion, reference in zip(completions, ground_truths):
        pred_ans = None
        is_correct = False

        try:
            pred_ans = parse(completion, extraction_config)
        except Exception:
            pred_ans = None

        if pred_ans is not None:
            try:
                true_ans = parse("$" + reference + "$")
                if true_ans is not None:
                    is_correct = verify(true_ans, pred_ans)
            except Exception:
                is_correct = False

        if is_correct == False:
            boxed_content = extract_boxed_string(completion)
            if boxed_content and boxed_content.strip() not in ["?", "???"]:
                try:
                    pred_ans = parse("$" + boxed_content + "$")
                except Exception:
                    pred_ans = None
            try:
                true_ans = parse("$" + reference + "$")
                if true_ans is not None:
                    is_correct = verify(true_ans, pred_ans)
            except Exception:
                is_correct = False

        rewards.append(1.0 if is_correct else 0.0)

    return rewards


def preprocess(sample):
    question = sample["question"]
    prompt_for_generation = (
        "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    return {"prompt": prompt_for_generation}


dataset = load_dataset(data_name, split="train[:80%]")
difficulty_level = 4.5
processed_dataset = dataset.filter(lambda example: example['difficulty'] <= difficulty_level)
processed_dataset = processed_dataset.remove_columns(['r1_solution_1', 'r1_solution_2', 'r1_solution_3'])
print(len(processed_dataset))
processed_dataset = processed_dataset.map(preprocess)

training_args = GRPOConfig(
    output_dir=output_dir,
    max_steps = 4200,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=3,
    logging_steps=10,
    learning_rate=3e-6,
    log_completions=True,
    num_completions_to_print=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    num_generations=8,
    bf16=True,
    max_completion_length=1024,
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
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
)

model = get_peft_model(model, lora_config)

trainer = GRPOTrainer(
    model=model,
    args=training_args,
    train_dataset=processed_dataset,
    reward_funcs=reward_fn,
)

print("--- Checking Trainable Parameters ---")
trainer.model.print_trainable_parameters()
print("------------------------------------")
trainer.train()

model_save_path_on_drive = '/content/drive/MyDrive/NLP_Praktikum/Qwen2.5_Math_1.5B/final'
os.makedirs(model_save_path_on_drive, exist_ok=True)

model.save_pretrained(model_save_path_on_drive)
tokenizer.save_pretrained(model_save_path_on_drive)