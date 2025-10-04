import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import glob
from datasets import Dataset
from data_preparation import prep_train

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from scipy.special import softmax

from IPython.display import display, Math, Latex

from transformers import (
    AutoModelForSequenceClassification, 
    TrainingArguments, Trainer, AutoTokenizer, 
    DataCollatorWithPadding
)
from torch.utils.data import DataLoader
from peft import PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"



# Tokenization function
def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=256)

le = LabelEncoder()

train_df = pd.read_csv('./data/train.csv')
test_df = pd.read_csv('./data/test.csv')

train, test, n_classes = prep_train(train_df, test_df)

LORA_PATH = '/models/lora'
MAX_LEN = 256

# Load model and Tokenizer
tokenizer = AutoTokenizer.from_pretrained(LORA_PATH)
gemma_model = 'google/gemma-3-270m-it'
model = AutoModelForSequenceClassification.from_pretrained(
    gemma_model,
    num_labels=n_classes,
    torch_dtype=torch.float16,
    device_map="auto",
)

model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

# Tokenize dataset
ds_test = Dataset.from_pandas(test[['text']])
ds_test = ds_test.map(tokenize, batched=True, remove_columns=['text'])

# Create data collator for efficient batching with padding
data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    max_length=MAX_LEN,  
    return_tensors="pt")

dataloader = DataLoader(
    ds_test,
    batch_size=8,  
    shuffle=False,
    collate_fn=data_collator,
    pin_memory=True,  
    num_workers=2   
)

# Fast inference loop
all_logits = []
device = next(model.parameters()).device

with torch.no_grad():
    for batch in tqdm(dataloader, desc="Inference"):
        # Move batch to device
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # Forward pass
        outputs = model(**batch)
        logits = outputs.logits
        
        # Convert bfloat16 to float32 then move to CPU and store
        all_logits.append(logits.float().cpu().numpy())

# Concatenate all logits
predictions = np.concatenate(all_logits, axis=0)

# Convert to probs
probs = softmax(predictions, axis=1)

# Get top predictions (all 65 classes ranked)
top_indices = np.argsort(-probs, axis=1)

# Decode to class names
flat_indices = top_indices.flatten()
decoded_labels = le.inverse_transform(flat_indices)
top_labels = decoded_labels.reshape(top_indices.shape)

# Create submission (top 3)
joined_preds = [" ".join(row[:3]) for row in top_labels]

sub = pd.DataFrame({
    "row_id": test.row_id.values,
    "Category:Misconception": joined_preds
})
sub.to_csv("submission_gemma.csv", index=False)

prob_data = []
for i in range(len(test)):
    prob_dict = {f"prob_{j}": probs[i, top_indices[i, j]] for j in range(25)}  # Top 25
    prob_dict['row_id'] = test.row_id.values[i]
    prob_dict['top_classes'] = " ".join(top_labels[i, :25])  # Top 25 class names
    prob_data.append(prob_dict)

prob_df = pd.DataFrame(prob_data)
prob_df.to_csv("submission_gemma_prob.csv", index=False)