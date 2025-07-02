from math_verify import parse, verify
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import torch

# --- Core Settings ---
# change the model you want to evaluate here
model_name = "Cris714C/Qwen2-1.5B-GRPO-GSM8K"
# model_name = "Qwen/Qwen2-1.5B-Instruct"

log_filename = "evaluation_log_1.5B-Instruct.txt"
data_name = "gsm8k"


# --- Device Check ---
if torch.cuda.is_available():
    print(f"✅ CUDA is available! Using device: {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    print("⚠️ CUDA not available. Using CPU.")
    device = "cpu"

# --- Load Model and Tokenizer ---
print(f"Loading model and tokenizer: {model_name}")
# When VRAM is limited, consider using quantization to load the model
# model = AutoModelForCausalLM.from_pretrained(model_name, load_in_4bit=True, device_map="auto")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto"
)
model.to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("Model and tokenizer loaded.")

# --- Load Dataset ---
print(f"Loading {data_name} dataset...")
dataset = load_dataset(data_name, "main", split="test")
print("Dataset loaded.")


# --- Model Evaluation Loop ---
correct = 0
total = 0

print(f"Starting evaluation... Results will be saved to '{log_filename}'")

with open(log_filename, 'w', encoding='utf-8') as log_file:
    for example in tqdm(dataset, desc=f"Evaluating {data_name}"):
        question = example["question"]

        # Parse the ground truth answer
        gold_answer = parse(example["answer"])

        # Generate a response from the model
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": question}
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(device)

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                do_sample=True,
                max_new_tokens=512,
                temperature=0.6,
            )
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # Extract the predicted answer from the response using the official parser
        predicted_answer = parse(response)

        is_correct = verify(gold_answer, predicted_answer)

        if is_correct:
            correct += 1
        total += 1

        # Log the results to the file
        log_file.write(f"[Question]: {question}\n")
        log_file.write(f"[Completion]: {response}\n")
        log_file.write(f"[Answer]: {predicted_answer}\n")
        log_file.write(f"[GT]: {gold_answer}\n")
        log_file.write(f"[Result]: {is_correct}\n")
        log_file.write(f"[Corrects]: {correct} of {total}\n")
        log_file.write("#"*200 + "\n")
        log_file.flush()

        print(f"[Question]: {question}\n[Completion]: {response}\n[Answer]: {predicted_answer}\n[True]: {gold_answer}\n[Corrects]: {correct}")
        print("#"*200)

# --- Final Result Output ---
print("\n--- Evaluation Complete ---")
if total > 0:
    accuracy = correct / total * 100
    final_result_str = f"✅ Final Accuracy on {data_name} (test): {accuracy:.2f}% ({correct}/{total})"
    with open(log_filename, 'a', encoding='utf-8') as log_file:
        log_file.write(final_result_str + "\n")
    print(final_result_str)

print(f"\nLog saved to: {log_filename}")


""" --- Log File Evaluation Loop ---"""
# LOG_FILE_PATH = "Path_log_file"

# print(f"Parsing log file: {LOG_FILE_PATH}")
# log_samples = parse_log_file(LOG_FILE_PATH)

# correct = 0
# total = 0

# if not log_samples:
#     print("No samples found in the log file. Exiting.")
# else:
#     print(f"Found {len(log_samples)} samples to test.\n")

# for i, sample in enumerate(tqdm(log_samples, desc="Testing Parser")):
#     completion = sample["completion"]
#     gold_str = sample["gold_answer_str"]
#     old_answer = sample["old_answer_str"]

#     gold_answer = parse(gold_str)
#     extracted_results = parse(completion)

#     old_true = verify(gold_answer, old_answer)
#     new_true = verify(gold_answer, extracted_results)

#     total += 1

#     if new_true:
#       correct += 1
#       print(f"\n===== SAMPLE {i+1} =====")
#       print(f"--- Model Completion ---\n{completion}")
#       print("\n--- Extraction Results ---")
#       print(f"Gold Answer (Ground Truth): {gold_answer}")
#       print(f"Old Parser Extraction: {old_answer}")
#       print(f"New Parser Extraction: {extracted_results}")
#       print("=" * 25)

# print(f"Correct = {correct}")
# print(f"Total = {total}")
# print(f"Accuracy = {correct/total}")