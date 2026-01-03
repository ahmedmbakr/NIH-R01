import os

model_name = "meta-llama/Meta-Llama-3.1-8B"
num_training_examples = 20000
num_validation_examples = 2000
num_test_examples = 2000
apply_sequence_length_to_tokenizer = None #  Set this value to None and it will use the default maximum sequence length of the model. Otherwise, set it to the desired value. For LLaMA-3.1-8B, the maximum is 131072. For LLaMA-3-8B, the maximum is 8192. 
tokenizer_padding_side = "left" # Note that you can change this value only if is_flash_attention2_enabled is set to False. Otherwise, it will be set to "left".
is_flash_attention2_enabled = True # If True, then, we will use flash-attention
hugging_face_cache_dir = "./.huggingface_cache"
hugging_face_login_allowed = True
# Training hyperparameters
skip_training = False
resume_training = False 
num_training_epochs = 1 
batch_size = 1
gradient_accumulation_steps = 5
learning_rate = 3e-5
num_eval_steps = 20
warmup_steps = num_eval_steps # This value is used with the linear learning rate scheduler. It is the number of steps to linearly increase the learning rate from 0 to the initial learning rate (learning_rate).
finetune_from_checkpoint = None
sequence_length = 4096
test_checkpoint_path = None
models_output_dir = "./LLaMA-finetuned-models"

min_encounter_years_in_input_seq = 2
num_years_to_predict_in_output_seq = 1