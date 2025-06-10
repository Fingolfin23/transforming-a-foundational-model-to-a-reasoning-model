from trl import RewardTrainer, RewardConfig
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from datasets import load_dataset, Dataset, load_from_disk
import re
import torch
import itertools

# -------- Step 1: Dataset Split --------
dataset = load_dataset("gsm8k", "main", split="train")

split_1 = dataset.train_test_split(test_size=0.2, seed=42)
reward_train_raw = split_1["test"]

# -------- Step 2: Load SLM generator --------
model_id = "Qwen/Qwen2-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

# -------- Step 3: Define utils --------
def extract_answer_gsm8k(text):
    match = re.search(r"####\s*(-?\d+)", text)
    return match.group(1) if match else None

def extract_answer_completion(text):
    match = re.search(r"<answer>(.*?)</answer>", text)
    return match.group(1) if match else None

def batched_generate_fn(questions, num=2, max_new_tokens=256):
    prompts = [
        f"Solve the following problem step by step. Then write your final answer inside <answer>...</answer> tags.\n\n{q}"
        for q in questions
    ]
    # prompts = [
    #     f"Solve the following problem step by step. Then write your final answer inside <answer>...</answer> tags."
    # ]
    results = generator(
        prompts,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        max_new_tokens=max_new_tokens,
        num_return_sequences=num,
        return_full_text=False,
        batch_size=4
    )

    # Flatten then group
    flat = [item for group in results for item in group]
    completions_grouped = [
        [r["generated_text"].strip() for r in flat[i:i+num]]
        for i in range(0, len(flat), num)
    ]
    return completions_grouped

def make_pairwise_dataset_batched_fixed_gt(gsm_dataset, num_completions_per_prompt=3, max_pairs=1000, verbose=True):
    questions = [sample["question"] for sample in gsm_dataset]
    answers = [sample["answer"] for sample in gsm_dataset]
    gt_values = [extract_answer_gsm8k(ans) for ans in answers]
    all_completions = batched_generate_fn(questions, num=num_completions_per_prompt)

    pairwise_data = []
    for idx, (question, answer_text, gt_answer, completions) in enumerate(zip(questions, answers, gt_values, all_completions)):
        print(f"Index: {idx}")
        wrong_completions = [c for c in completions if extract_answer_completion(c) != gt_answer]

        if not wrong_completions:
            wrong_completions = completions[:1]

        gt_answer_tagged = f"<answer>{gt_answer}</answer>"
        chosen = answer_text + "\nThe answer is: " + gt_answer_tagged
        # chosen = answer_text + gt_answer_tagged

        for rejected in wrong_completions:
            pairwise_data.append({
                "prompt": question,
                "chosen": chosen,
                "rejected": rejected
            })

            if len(pairwise_data) >= max_pairs:
                if verbose:
                    print(f"[Done] Reached {max_pairs} pairs.")
                return Dataset.from_list(pairwise_data)

        # if verbose and len(pairwise_data) % 5 == 0:
        #     print(f"[Progress] Collected {len(pairwise_data)} pairs...")

    if verbose:
        print(f"[Finished] Total collected: {len(pairwise_data)}")
    return Dataset.from_list(pairwise_data)

# -------- Step 5: Generate & save (batched) --------
subset = reward_train_raw.select(range(min(len(reward_train_raw), 1000)))
pairwise_dataset = make_pairwise_dataset_batched_fixed_gt(subset, num_completions_per_prompt=4, max_pairs=3000, verbose=True)
pairwise_dataset.save_to_disk("gsm8k_pairwise_reward_dataset")

print(f"Total examples: {len(pairwise_dataset)}")
print(pairwise_dataset[0])

class RewardDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, dataset, max_length=512):
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        prompt = sample["prompt"]
        chosen = prompt + "\n" + sample["chosen"]
        rejected = prompt + "\n" + sample["rejected"]

        chosen_enc = self.tokenizer(chosen, truncation=True, padding="max_length", max_length=self.max_length, return_tensors="pt")
        rejected_enc = self.tokenizer(rejected, truncation=True, padding="max_length", max_length=self.max_length, return_tensors="pt")

        return {
            "input_ids_chosen": chosen_enc["input_ids"].squeeze(),
            "attention_mask_chosen": chosen_enc["attention_mask"].squeeze(),
            "input_ids_rejected": rejected_enc["input_ids"].squeeze(),
            "attention_mask_rejected": rejected_enc["attention_mask"].squeeze(),
        }

def reward_data_collator(features):
    batch = {
        "input_ids_chosen": torch.stack([torch.tensor(f["input_ids_chosen"]) for f in features]),
        "attention_mask_chosen": torch.stack([torch.tensor(f["attention_mask_chosen"]) for f in features]),
        "input_ids_rejected": torch.stack([torch.tensor(f["input_ids_rejected"]) for f in features]),
        "attention_mask_rejected": torch.stack([torch.tensor(f["attention_mask_rejected"]) for f in features]),
    }
    return batch


dataset = load_from_disk("gsm8k_pairwise_reward_dataset")
def preprocess(example):
    chosen = example["prompt"] + "\n" + example["chosen"]
    rejected = example["prompt"] + "\n" + example["rejected"]
    chosen_enc = tokenizer(chosen, padding="max_length", truncation=True, max_length=512)
    rejected_enc = tokenizer(rejected, padding="max_length", truncation=True, max_length=512)
    return {
        "input_ids_chosen": chosen_enc["input_ids"],
        "attention_mask_chosen": chosen_enc["attention_mask"],
        "input_ids_rejected": rejected_enc["input_ids"],
        "attention_mask_rejected": rejected_enc["attention_mask"],
    }

model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=1)
tokenizer = AutoTokenizer.from_pretrained("roberta-base")
tokenizer.pad_token = tokenizer.eos_token
tokenized_dataset = dataset.remove_columns(
    [col for col in dataset.column_names if col.startswith("input_ids")]
).map(preprocess)

training_args = RewardConfig(
    output_dir="reward_model_roberta_gsm8k",
    per_device_train_batch_size=8,
    num_train_epochs=3,
    learning_rate=5e-5,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
    # remove_unused_columns=False.
)

trainer = RewardTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,  # dataset processed with your tokenizer
    data_collator=reward_data_collator,  # optional custom collator
)

trainer.train()
trainer.save_model("reward_model_roberta_gsm8k")