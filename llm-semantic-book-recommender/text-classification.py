#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd

books = pd.read_csv("books_cleaned.csv")


# In[2]:


books["categories"].value_counts().reset_index()


# In[3]:


books["categories"].value_counts().reset_index().query("count > 50")


# In[4]:


books[books["categories"] == "Juvenile Fiction"]


# In[5]:


books[books["categories"] == "Juvenile Nonfiction"]


# In[6]:


category_mapping = {'Fiction' : "Fiction",
 'Juvenile Fiction': "Children's Fiction",
 'Biography & Autobiography': "Nonfiction",
 'History': "Nonfiction",
 'Literary Criticism': "Nonfiction",
 'Philosophy': "Nonfiction",
 'Religion': "Nonfiction",
 'Comics & Graphic Novels': "Fiction",
 'Drama': "Fiction",
 'Juvenile Nonfiction': "Children's Nonfiction",
 'Science': "Nonfiction",
 'Poetry': "Fiction"}

books["simple_categories"] = books["categories"].map(category_mapping)


# In[7]:


books


# In[8]:


books[~(books["simple_categories"].isna())]


# In[9]:


from transformers import pipeline

fiction_categories = ["Fiction", "Nonfiction"]

pipe = pipeline("zero-shot-classification",
                model="facebook/bart-large-mnli",
                device="mps")


# In[11]:


sequence = books.loc[books["simple_categories"] == "Fiction", "description"].reset_index(drop=True)[0]


# In[12]:


pipe(sequence, fiction_categories)


# In[13]:


import numpy as np

max_index = np.argmax(pipe(sequence, fiction_categories)["scores"])
max_label = pipe(sequence, fiction_categories)["labels"][max_index]
max_label


# In[14]:


def generate_predictions(sequence, categories):
    predictions = pipe(sequence, categories)
    max_index = np.argmax(predictions["scores"])
    max_label = predictions["labels"][max_index]
    return max_label


# In[15]:


from tqdm import tqdm

actual_cats = []
predicted_cats = []

for i in tqdm(range(0, 300)):
    sequence = books.loc[books["simple_categories"] == "Fiction", "description"].reset_index(drop=True)[i]
    predicted_cats += [generate_predictions(sequence, fiction_categories)]
    actual_cats += ["Fiction"]


# In[16]:


for i in tqdm(range(0, 300)):
    sequence = books.loc[books["simple_categories"] == "Nonfiction", "description"].reset_index(drop=True)[i]
    predicted_cats += [generate_predictions(sequence, fiction_categories)]
    actual_cats += ["Nonfiction"]


# In[17]:


predictions_df = pd.DataFrame({"actual_categories": actual_cats, "predicted_categories": predicted_cats})


# In[18]:


predictions_df


# In[19]:


predictions_df["correct_prediction"] = (
    np.where(predictions_df["actual_categories"] == predictions_df["predicted_categories"], 1, 0)
)


# In[20]:


predictions_df["correct_prediction"].sum() / len(predictions_df)


# In[21]:


isbns = []
predicted_cats = []

missing_cats = books.loc[books["simple_categories"].isna(), ["isbn13", "description"]].reset_index(drop=True)


# In[22]:


for i in tqdm(range(0, len(missing_cats))):
    sequence = missing_cats["description"][i]
    predicted_cats += [generate_predictions(sequence, fiction_categories)]
    isbns += [missing_cats["isbn13"][i]]


# In[23]:


missing_predicted_df = pd.DataFrame({"isbn13": isbns, "predicted_categories": predicted_cats})


# In[24]:


missing_predicted_df


# In[25]:


books = pd.merge(books, missing_predicted_df, on="isbn13", how="left")
books["simple_categories"] = np.where(books["simple_categories"].isna(), books["predicted_categories"], books["simple_categories"])
books = books.drop(columns = ["predicted_categories"])


# In[27]:


books


# In[28]:


books[books["categories"].str.lower().isin([
    "romance",
    "science fiction",
    "scifi",
    "fantasy",
    "horror",
    "mystery",
    "thriller",
    "comedy",
    "crime",
    "historical"
])]


# In[29]:


books.to_csv("books_with_categories.csv", index=False)

