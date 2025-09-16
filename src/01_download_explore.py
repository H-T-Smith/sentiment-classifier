# src/01_download_explore.py
from datasets import load_dataset
import pandas as pd
from collections import Counter

# load imdb dataset
ds = load_dataset("imdb")  # downloads train/test automatically

# quick inspect
print(ds)
train = ds["train"].to_pandas()
test  = ds["test"].to_pandas()

print("train shape:", train.shape)
print("test shape: ", test.shape)
print(train.head(3))

# label distribution
print("train label counts:", Counter(train["label"]))
print("test label counts: ", Counter(test["label"]))
