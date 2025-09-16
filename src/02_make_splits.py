# src/02_make_splits.py
from datasets import load_dataset

ds = load_dataset("imdb")
# create validation from train
split = ds["train"].train_test_split(test_size=0.1, seed=42)
train = split["train"]
valid = split["test"]
test = ds["test"]

# Optionally create a small subset for fast experiments
small_train = train.shuffle(seed=42).select(range(2000))   # 2000 for quick runs
small_valid = valid.shuffle(seed=42).select(range(500))

# save to disk
train.save_to_disk("../data/train_full")
valid.save_to_disk("../data/valid_full")
test.save_to_disk("../data/test_full")
small_train.save_to_disk("../data/train_small")
small_valid.save_to_disk("../data/valid_small")

print("Saved full and small splits in data/")
