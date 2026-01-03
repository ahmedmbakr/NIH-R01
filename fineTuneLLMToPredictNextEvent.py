###!
# @file fineTuneLLMToPredictNextEvent.py
# @brief This script fine-tunes a language model to predict the events in the next encounter (a list of ~2K ICD-10 codes) based on the previous encounters' events. The previous encounters events are represented as a Tuple of (date, ICD-10 code) pairs.
# The ICD-10 codes consists of the last 3 characters of the full ICD-10 code to reduce the number of events to learn/predict. This results in ~2K unique ICD-10 codes.
# The script uses the HuggingFace Transformers library to fine-tune a pre-trained language model on the sequences of events.
###

################################################# Importing Libraries #################################################
import os
from typing import Dict, List, Tuple
import torch
from datasets import load_dataset, concatenate_datasets
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training, AutoPeftModelForCausalLM, PeftConfig#, merge_lora_weights
from transformers import (
    AutoModelForCausalLM,
    # AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)

# Note: TRL is a library developed by Hugging Face that simplifies fine-tuning of instruct LLMs.
from trl import SFTTrainer, SFTConfig

import random
import numpy as np

from trl.trainer import ConstantLengthDataset
from huggingface_hub import login

import torch
import pandas as pd
from datasets import Dataset, DatasetDict

from torch.utils.data import DataLoader

from torch.nn.utils.rnn import pad_sequence
import torch

import matplotlib.pyplot as plt

from peft.utils import TaskType

from transformers import AutoTokenizer, GenerationConfig, PreTrainedTokenizer
import torch
import torch.nn.functional as F
from time import perf_counter

from tqdm import tqdm  # Import tqdm for the progress bar
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from scipy.special import softmax
import pickle
from torch.optim.lr_scheduler import LambdaLR
from collections import Counter
import shutil
import gc

from read_data import UCSF_ICD_DataReader
from datetime import datetime
########################################### End of Importing Libraries ################################################

################################################# Global Variables ####################################################
PROMPT_WITH_INPUT = (
    "The following is a list of patient encounters represented as (date, ICD-10 code) pairs:\n"
    "## Inputs:\n"
    "{input}\n"
    "## Task:\n"
    "Based on the above encounters, predict the ICD-10 codes for the next year, separated by comma, for that patient."
    "Provide your answer as a list of ICD-10 codes only, without dates or any additional text.\n"
    "## Response:\n"
)  # Prompt template when there is an input

LABELS = (
    "Next encounter ICD-10 codes:"
)

PROMPT_WITH_INPUT_AND_EXAMPLES = (
    "The following is a list of patient encounters represented as (date, ICD-10 code) pairs:\n"
    "## Examples:\n"
    "{examples}\n\n"
    "Now, based on the above examples, predict the ICD-10 codes for the next encounter date given the following input:\n"
    "## Inputs:\n" 
    "{input}\n"
    "## Task:\n"
    "Based on the above encounters, predict the ICD-10 codes, separated by comma, for the next year for that patient."
    "Provide your answer as a list of ICD-10 codes only, without dates or any additional text.\n"
    "## Response:\n"
)  # Prompt template when there is an input and examples

########################################### End of Global Variables ###################################################

def tokenize_function(examples: List[str], tokenizer: PreTrainedTokenizer, config) -> Dict:
    """Tokenize a list of examples."""
    tokenized_examples = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=config.apply_sequence_length_to_tokenizer, # The model maximum length for LLaMA-3.1 is 128K tokens. On the other hand LLaMA-3 is 8,192 tokens.
            truncation=True,
        )
        for text in examples
    ]
    print(f"Examples tokenized successfully. Note that any example that exceed the model's maximum length ({tokenizer.model_max_length}) has been truncated.")
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_examples]
    # import copy
    # labels = copy.deepcopy(input_ids)
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_examples
    ]
    # labels_lens = copy.deepcopy(input_ids_lens)

    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )

class UCSF_ICD_Sequence_DataReader(torch.utils.data.Dataset):
    def __init__(self, input_sequences: Dict[str, List[Tuple[datetime, str]]], label_sequences: Dict[str, List[Tuple[datetime, str]]], tokenizer: PreTrainedTokenizer, config, few_shot_examples_str: str = "", dataset_name: str = "train"):
        """
        Docstring for __init__
        
        :param input_sequences: Each key is a patient ID and the value is a list of (date, ICD-10 code) tuples representing the input sequence of encounters for that patient.
        :param label_sequences: Each key is a patient ID and the value is a list of (date, ICD-10 code) tuples representing the label sequence of encounters for that patient.
        :param tokenizer: Description
        :param config: Description
        :param few_shot_examples_str: If empty, no few-shot examples are used. Otherwise, this string contains the few-shot examples to be included in the prompt.
        """
        self.input_sequences = input_sequences
        self.label_sequences = label_sequences
        self.tokenizer = tokenizer
        self.config = config
        self.few_shot_examples_str = few_shot_examples_str

        input_sequences_str = [ ','.join([f"{date}:{code}" for date, code in seq]) for seq in self.input_sequences.values()]
        label_sequences_str = [ ','.join([f"{code}" for date, code in seq]) for seq in self.label_sequences.values()]

        if len(self.few_shot_examples_str) > 0:
            inputs = [PROMPT_WITH_INPUT_AND_EXAMPLES.format(examples=self.few_shot_examples_str, input=input_seq) for input_seq in input_sequences_str]
        else:
            inputs = [PROMPT_WITH_INPUT.format(input=input_seq) for input_seq in input_sequences_str]
        labels = [LABELS + " " + label_seq for label_seq in label_sequences_str]

        if dataset_name != "test":
            import copy
            full_inputs = [inp + " " + lab for inp, lab in zip(inputs, labels)]
            tokenized_examples = tokenize_function(full_inputs, tokenizer, config)
            self.input_ids = tokenized_examples["input_ids"]
            self.labels = copy.deepcopy(self.input_ids)
            tokenized_inputs = tokenize_function(inputs, tokenizer, config)
            for idx, (label, inputLen) in enumerate(zip(self.labels, tokenized_inputs['input_ids_lens'])):
                if inputLen < len(self.labels[idx]):
                    label[:inputLen] = -100 # Any negative value will be ignored by the loss function.
                else:
                    raise ValueError("The input length is longer than the label length. This should not happen.") # Safe guard for debugging.
        else:
            self.input_ids = tokenize_function(inputs, tokenizer, config)["input_ids"]
            self.labels = tokenize_function(labels, tokenizer, config)["labels"]

    # Destructor
    def __del__(self):
        """Destructor for the dataset class."""
        del self.input_ids
        del self.labels

    def __len__(self) -> int:
        """This function returns the length of the dataset when len() is called on the dataset.

        Returns:
            int: The length of the dataset.
        """
        return len(self.input_ids)
    
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """This function returns an item from the dataset when the dataset is indexed.

        Args:
            index (int): The index of the item to return.

        Returns:
            Dict[str, torch.Tensor]: A dictionary containing the input_ids and labels.
        """
        return dict(
            input_ids=self.input_ids[index],
            labels=self.labels[index],
        )

def create_datasets(config):
    ucsf_ICD_reader = UCSF_ICD_DataReader(
        parquet_folder_full_path="data",
        parquet_file_name_pattern="combined_sequence_*.parquet"
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = config.tokenizer_padding_side

    train_sequences = ucsf_ICD_reader.transform_all_patients_encounters_to_sequences(ucsf_ICD_reader.train_parquet_file_full_paths, post_processing=True, limit_num_entires=config.num_training_examples, load_saved=True, load_saved_set_name='train')

    train_input_sequences, train_label_sequences = ucsf_ICD_reader.split_all_patients_sequences_into_input_and_label(
        train_sequences, min_encounter_years_in_input_seq=config.min_encounter_years_in_input_seq, num_years_to_predict_in_output_seq=config.num_years_to_predict_in_output_seq
    )

    train_dataset = UCSF_ICD_Sequence_DataReader(
        input_sequences=train_input_sequences,
        label_sequences=train_label_sequences,
        tokenizer=tokenizer,
        config=config,
        few_shot_examples_str="", 
        dataset_name="train"
    )

    val_sequences = ucsf_ICD_reader.transform_all_patients_encounters_to_sequences(ucsf_ICD_reader.validation_parquet_file_full_paths, post_processing=True, limit_num_entires=config.num_validation_examples, load_saved=True, load_saved_set_name='validation')

    val_input_sequences, val_label_sequences = ucsf_ICD_reader.split_all_patients_sequences_into_input_and_label(
        val_sequences, min_encounter_years_in_input_seq=config.min_encounter_years_in_input_seq, num_years_to_predict_in_output_seq=config.num_years_to_predict_in_output_seq
    )

    val_dataset = UCSF_ICD_Sequence_DataReader(
        input_sequences=val_input_sequences,
        label_sequences=val_label_sequences,
        tokenizer=tokenizer,
        config=config,
        few_shot_examples_str="",
        dataset_name="validation"
    ) 

    test_sequences = ucsf_ICD_reader.transform_all_patients_encounters_to_sequences(ucsf_ICD_reader.test_parquet_file_full_paths, post_processing=True, limit_num_entires=config.num_test_examples, load_saved=True, load_saved_set_name='test')

    test_input_sequences, test_label_sequences = ucsf_ICD_reader.split_all_patients_sequences_into_input_and_label(
        test_sequences, min_encounter_years_in_input_seq=config.min_encounter_years_in_input_seq, num_years_to_predict_in_output_seq=config.num_years_to_predict_in_output_seq
    )

    test_dataset = UCSF_ICD_Sequence_DataReader(
        input_sequences=test_input_sequences,
        label_sequences=test_label_sequences,
        tokenizer=tokenizer,
        config=config,
        few_shot_examples_str="",
        dataset_name="test"
    )

    return train_dataset, val_dataset, test_dataset, tokenizer

def print_examples_from_dataset(dataset: UCSF_ICD_Sequence_DataReader, tokenizer: PreTrainedTokenizer, num_examples: int, dataset_name: str):
    print(f"\n--- {dataset_name} Dataset Examples ---")
    for i in range(min(num_examples, len(dataset.input_ids))):
        input_text = tokenizer.decode(dataset.input_ids[i], skip_special_tokens=True)
        non_zero_labels = dataset.labels[i][dataset.labels[i] != -100]
        label_text = tokenizer.decode(non_zero_labels, skip_special_tokens=True)
        print(f"\nExample {i+1}:")
        print(f"Input: {input_text}")
        print(f"Label: {label_text}")
    print(f"--- End of {dataset_name} Dataset Examples ---\n")

class DataCollatorForCausalLM(object):
    """Data collator for causal language modeling for fine-tuning LLaMA-3.1."""

    def __init__(self, tokenizer: PreTrainedTokenizer):
        self.tokenizer: PreTrainedTokenizer = tokenizer

    def __del__(self):
        """Destructor for the data collator class."""
        del self.tokenizer
    
    def __call__(self, examples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Collate the examples into a batch.

        Args:
            examples (List[Dict[str, torch.Tensor]]): A list of examples.

        Returns:
            Dict[str, torch.Tensor]: A dictionary containing the input_ids and labels.
        """
        input_ids = pad_sequence([example['input_ids'] for example in examples], batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = pad_sequence([example['labels'] for example in examples], batch_first=True, padding_value=-100) # Padd the labels with the value -100 to ignore them during training

        # Ensure that labels are not entirely masked
        if torch.all(labels == -100):
            raise ValueError("All labels are masked; cannot compute loss.")

        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id), # The attention mask is 1 for real tokens and 0 for padding tokens
        )

        len_input_ids = input_ids.ne(self.tokenizer.pad_token_id).sum(dim=1)
        len_labels = labels.ne(-100).sum(dim=1)
    
class MemoryUsageCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            if torch.cuda.is_available():
                for device_index in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(device_index)
                    total_memory = props.total_memory / (1024 ** 2)  # in MB
                    allocated = torch.cuda.memory_allocated(device_index) / (1024 ** 2) # This tells you how much GPU memory is actively being used by your tensors and operations. It's like the amount of water currently filling your glass.
                    reserved = torch.cuda.memory_reserved(device_index) / (1024 ** 2) # This tells you how much GPU memory PyTorch has set aside (or "reserved") for potential future use. Even if the glass isn't full, PyTorch might reserve more water than you're currently drinking so it doesn't have to go back to the tap every time
                    print(f"Step {state.global_step} - GPU {device_index}: "
                        f"allocated: {allocated:.2f} MB, reserved: {reserved:.2f} MB, "
                        f"allowed (total): {total_memory:.2f} MB,"                 
                        f"allocated / total: {reserved:.2f}/{total_memory:.2f}={100 * reserved / total_memory:.2f}%")
        return control
    
def print_formated_time(time_taken, beginning_str):
    print(f"{beginning_str} time: {time_taken // 3600:.2f} hours, {(time_taken % 3600) // 60:.2f} minutes, {time_taken % 60:.2f} seconds.")

def plot_losses_from_training_logs(trainer, num_eval_steps, models_output_dir):
    # Extract training and evaluation losses along with their steps/epochs
    train_logs = [log for log in trainer.state.log_history if "loss" in log and "eval_loss" not in log]
    eval_losses = [log['eval_loss'] for log in trainer.state.log_history if "eval_loss" in log]
    learning_rates = [log["learning_rate"] for log in trainer.state.log_history if "learning_rate" in log]

    # Extract loss values and corresponding steps/epochs
    # training steps are num_eval_steps apart
    train_steps = [(i + 1) * num_eval_steps for i, _ in enumerate(train_logs)]
    train_losses = [log["loss"] for log in train_logs]

    eval_steps = [(i + 1) * num_eval_steps for i, _ in enumerate(eval_losses)]

    lowest_eval_loss = min(eval_losses)
    lowest_evaluation_checkpoint = eval_steps[eval_losses.index(lowest_eval_loss)]
    last_checkpoint_num = eval_steps[-1]

    print("Lowest evaluation loss: ", lowest_eval_loss)

    plt.figure(figsize=(10,5))

    # Plot training loss
    plt.plot(train_steps, train_losses, 'o-', label="Training Loss", color='green')

    # Plot evaluation loss
    plt.plot(eval_steps, eval_losses, 'x-', label="Evaluation Loss", color='red')

    plt.xlabel("Logging Step")
    plt.ylabel("Loss")
    plt.title("Training and Evaluation Loss over Time")
    plt.legend()
    plt.grid(True)
    save_training_file_full_path = os.path.join(models_output_dir, "training_eval_loss.png")
    save_csv_file_full_path = os.path.join(models_output_dir, "training_eval_loss.csv")
    plt.savefig(save_training_file_full_path)
    # Print a tuple of (train_steps, train_losses, eval_steps, eval_losses) to a csv file
    with open(save_csv_file_full_path, 'w') as f:
        f.write("train_steps,train_losses,eval_steps,eval_losses,learning_rates\n")
        for train_step, train_loss, eval_step, eval_loss, learning_rate in zip(train_steps, train_losses, eval_steps, eval_losses, learning_rates):
            f.write(f"{train_step},{train_loss},{eval_step},{eval_loss},{learning_rate}\n")
    print(f"Plot saved to {save_training_file_full_path}")
    print(f"CSV file saved to {save_csv_file_full_path}")

    return lowest_evaluation_checkpoint, last_checkpoint_num
    
def fine_tune_model(model, train_dataset, val_dataset, data_collator, tokenizer, config):
    model = prepare_model_for_kbit_training(model)
    # #Configure the pad token in the model
    model.config.pad_token_id = tokenizer.pad_token_id

    model.config.use_cache = False # AB: Do not use any previous cached values for the model.
    # model.config.pretraining_tp = 1 # TODO: AB: I got this value from this post: https://medium.com/@rschaeffer23/how-to-fine-tune-llama-3-1-8b-instruct-bf0a84af7795 and I do not know what it does.

    total_steps = (config.num_training_epochs * len(train_dataset) // config.batch_size) // config.gradient_accumulation_steps

    # Training hyperparameters
    training_arguments = SFTConfig(
            output_dir=config.models_output_dir,
            eval_strategy="steps", # The evaluation strategy to adopt during training. Possible values are: `"no"`: No evaluation is done during training. - `"steps"`: Evaluation is done (and logged) every `eval_steps`. - `"epoch"`: Evaluation is done at the end of each epoch.
            do_eval=True,
            do_predict=True,
            optim="paged_adamw_8bit",
            per_device_train_batch_size=config.batch_size, # helps manage the immediate memory demands, ensuring that each training step does not exceed the available memory
            gradient_accumulation_steps=config.gradient_accumulation_steps, # how many forward and backward passes are made before performing an optimization step (i.e., updating the model's weights). It compensates for the smaller per-device batch size. It allows us to maintain a larger effective batch size, helping the model to benefit from the stability of larger batches while adhering to memory constraints
            per_device_eval_batch_size=config.batch_size,
            log_level="debug",
            logging_steps=config.num_eval_steps, # The loss will be logged every logging_steps
            learning_rate=config.learning_rate, 
            eval_steps=config.num_eval_steps, # The model will be evaluated every eval_steps
            num_train_epochs=config.num_training_epochs,
            max_steps=total_steps,
            save_steps=config.num_eval_steps,
            warmup_steps=config.warmup_steps, # The model will start evaluation after the warmup step. It is set to 0 when the client number is higher than 1 to mimic what happens when we finetune the model from scratch with one client owning the entire dataset.
            lr_scheduler_type="linear",
            dataset_text_field="text", # The name of the field that contains the text data. "labels" is the default classification results field name.
            max_seq_length=config.sequence_length, # AB: I could not increase this number on the 12GB GPU that I have.
    )

    if config.finetune_from_checkpoint:
        model = PeftModel.from_pretrained(model, config.finetune_from_checkpoint, is_trainable=True) # AB: It is very important to set is_trainable=True to allow the model to be trained. Otherwise, the weights are freezed.
        peft_config = None
        print(f"Update the checkpoint to a a local previously trained checkpoint ({config.finetune_from_checkpoint}).")
    else:
        # define the configuration of LoRA.
        # I also target as many modules as possible. Here, I chose all the “proj” modules but there are more. You can find them all by running “print(model)”. Note that adding more modules may improve the performance but it also adds trainable parameters that will consume more VRAM.
        peft_config = LoraConfig(
                lora_alpha=16,
                lora_dropout=0.05,
                r=16,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                target_modules= ['k_proj', 'q_proj', 'v_proj', 'o_proj', "gate_proj", "down_proj", "up_proj"] # TODO: AB: comment to use all modules. Specify them if an error occurs.
        )

    # TODO: AB: See the impact of using Trainer instead of SFTTrainer
    trainer = SFTTrainer(
                model=model,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                peft_config=peft_config,
                tokenizer=tokenizer,
                data_collator=data_collator,
                args=training_arguments,
        )

    trainer.add_callback(MemoryUsageCallback)
    
    # Calculate total_training_steps and take the gradient accumulation steps into account
    total_training_steps = (config.num_training_epochs * len(train_dataset) // config.batch_size) // config.gradient_accumulation_steps
    print("Total training steps: ", total_training_steps)

    tic = perf_counter() # Start the timer. This is used to measure the training time.
    # Start the training:

    trainer.train(resume_from_checkpoint=config.resume_training)
    toc = perf_counter() # End the timer
    # Print the training time in hours, minutes, and seconds
    time_taken = toc - tic
    print_formated_time(time_taken, "Training")

    # Plot the training loss and the evaluation loss
    lowest_evaluation_checkpoint, last_checkpoint_num = plot_losses_from_training_logs(trainer, config.num_eval_steps, config.models_output_dir)

    # Save the lowest evaluation checkpoint
    script_dir = os.path.dirname(os.path.abspath(__file__)) # Get the directory of the script
    important_checkpoints_dir = os.path.join(script_dir, "important-checkpoints")
    os.makedirs(important_checkpoints_dir, exist_ok=True)
    checkpoint_name = f"client1-checkpoint-{lowest_evaluation_checkpoint}"
    best_checkpoint_path = os.path.join(important_checkpoints_dir, checkpoint_name)
    source_checkpoint_path = os.path.join(config.models_output_dir, f"checkpoint-{lowest_evaluation_checkpoint}")
    # If best_checkpoint_path exists, remove it
    if os.path.exists(best_checkpoint_path):
        shutil.rmtree(best_checkpoint_path)
    # Copy the checkpoint to the important checkpoints directory
    shutil.copytree(source_checkpoint_path, best_checkpoint_path)
    print(f"Lowest evaluation checkpoint saved to {best_checkpoint_path}")

    last_checkpoint_name = f"client1-checkpoint-{last_checkpoint_num}"
    last_checkpoint_path = os.path.join(important_checkpoints_dir, last_checkpoint_name)
    source_checkpoint_path = os.path.join(config.models_output_dir, f"checkpoint-{last_checkpoint_num}")
    # If last_checkpoint_path exists, remove it
    if os.path.exists(last_checkpoint_path):
        shutil.rmtree(last_checkpoint_path)
    # Copy the checkpoint to the important checkpoints directory
    shutil.copytree(source_checkpoint_path, last_checkpoint_path)
    print(f"Last checkpoint saved to {last_checkpoint_path}")

    return trainer, best_checkpoint_path, last_checkpoint_path

def print_dataset_statistics(set_name, tokenizer, tokenized_dataset, sequence_length, models_output_dir):
    decoded_notes = [tokenizer.decode(tokenized_example["input_ids"], skip_special_tokens=True) for tokenized_example in tokenized_dataset]
    notes_lengths = [len(note.split()) for note in decoded_notes]
    tokens_lengths = [len(tokenized_example["input_ids"]) for tokenized_example in tokenized_dataset]
    decoded_dataset = [tokenizer.decode(tokenized_example["input_ids"], skip_special_tokens=True) for tokenized_example in tokenized_dataset]
    max_length_notes = max(notes_lengths)
    min_length_notes = min(notes_lengths)
    total_num_notes = len(decoded_dataset)
    avg_length_notes = sum(notes_lengths) / len(decoded_dataset)
    max_length_tokens = max(tokens_lengths)
    min_length_tokens = min(tokens_lengths)
    total_num_tokens = sum(tokens_lengths)
    avg_length_tokens = total_num_tokens / len(decoded_dataset)
    num_notes_with_length_greater_than_sequence_length = sum([1 for length in notes_lengths if length > sequence_length])
    num_notes_with_num_tokens_greater_than_sequence_length = sum([1 for length in tokens_lengths if length > sequence_length])

    print(f"Statistics for the {set_name} dataset:")
    print(f"\tNumber of examples: {len(decoded_dataset)}")
    print(f"\tMaximum length (words) of the discharge notes: {max_length_notes}")
    print(f"\tMinimum length (words) of the discharge notes: {min_length_notes}")
    print(f"\tAverage length (words) of the discharge notes: {avg_length_notes}")
    print(f"\tNumber of discharge notes with length greater than the sequence length ({sequence_length}): {num_notes_with_length_greater_than_sequence_length}/{len(decoded_dataset)} ({(100 * num_notes_with_length_greater_than_sequence_length / len(decoded_dataset)):.2f}%)")
    print(f"\tMaximum length (tokens) of the discharge notes: {max_length_tokens}")
    print(f"\tMinimum length (tokens) of the discharge notes: {min_length_tokens}")
    print(f"\tAverage length (tokens) of the discharge notes: {avg_length_tokens:.2f}")
    print(f"\tNumber of discharge notes with number of tokens greater than the sequence length ({sequence_length}): {num_notes_with_num_tokens_greater_than_sequence_length}/{len(decoded_dataset)} ({( 100 * num_notes_with_num_tokens_greater_than_sequence_length / len(decoded_dataset)):.2f}%)")
    print(f"\tTotal number of tokens in the discharge notes: {format_number_of_tokens(total_num_tokens)}")

    # plot_text_length_histogram(set_name, tokenized_dataset, decoded_dataset, models_output_dir)

def format_number_of_tokens(number_of_tokens):
    """The function formats the number of tokens to be more readable. It converts it to a number of billions, millions, or thousands."""
    if number_of_tokens >= 1e9:
        return str(round(number_of_tokens / 1e9, 2)) + "B"
    elif number_of_tokens >= 1e6:
        return str(round(number_of_tokens / 1e6, 2)) + "M"
    elif number_of_tokens >= 1e3:
        return str(round(number_of_tokens / 1e3, 2)) + "K"
    else:
        return str(number_of_tokens)


def main():
    import textGen_Config as config
    # config.config_init() # Initialize the configurations
    # print_configurations(config)

    ucsf_ICD_reader = UCSF_ICD_DataReader(
        parquet_folder_full_path="data",
        parquet_file_name_pattern="combined_sequence_*.parquet"
    )

    train_dataset, val_dataset, test_dataset, tokenizer = create_datasets(config)

    print_dataset_statistics("train", tokenizer, train_dataset, config.sequence_length, config.models_output_dir)
    print_dataset_statistics("validation", tokenizer, val_dataset, config.sequence_length, config.models_output_dir)
    print_dataset_statistics("test", tokenizer, test_dataset, config.sequence_length, config.models_output_dir)

    print_examples_from_dataset(train_dataset, tokenizer, num_examples=3, dataset_name="Training")
    print_examples_from_dataset(val_dataset, tokenizer, num_examples=3, dataset_name="Validation")
    print_examples_from_dataset(test_dataset, tokenizer, num_examples=3, dataset_name="Testing")

    collator_obj = DataCollatorForCausalLM(tokenizer)

    # Load the model and prepare it for QLoRA
    #Quantization configuration
    compute_dtype = getattr(torch, "float16")
    bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
    )
    if not config.is_flash_attention2_enabled:
        model = AutoModelForCausalLM.from_pretrained(
                config.model_name, quantization_config=bnb_config, device_map="auto", cache_dir=config.hugging_face_cache_dir,
                local_files_only=(not config.hugging_face_login_allowed)
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
                config.model_name, quantization_config=bnb_config, device_map="auto", attn_implementation="flash_attention_2", cache_dir=config.hugging_face_cache_dir, local_files_only=(not config.hugging_face_login_allowed)
        )

    if config.skip_training and config.test_checkpoint_path is not None:
        model = PeftModel.from_pretrained(model, config.test_checkpoint_path) # This model affects this cell and the next cell that calculates the validation accuracy on the test dataset.
    elif not config.skip_training:
        trainer, best_checkpoint_path, last_checkpoint_path = fine_tune_model(
            model,
            train_dataset,
            val_dataset,
            collator_obj,
            tokenizer,
            config
        )
    else:
        trainer = None
        best_checkpoint_path = None
        last_checkpoint_path = None

    

if __name__ == "__main__":
    main()