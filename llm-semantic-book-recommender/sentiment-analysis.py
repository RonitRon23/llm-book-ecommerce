#!/usr/bin/env python
# coding: utf-8

# In[1]:
import pandas as pd
books = pd.read_csv("books_with_categories.csv")
# In[2]:
from transformers import pipeline
classifier = pipeline("text-classification",
                      model="j-hartmann/emotion-english-distilroberta-base",
                      top_k = None,
                      device = "mps")
classifier("I love this!")
# In[3]:
books["description"][0]
# In[4]:
classifier(books["description"][0])

# In[5]:
classifier(books["description"][0].split("."))
# In[6]:
sentences = books["description"][0].split(".")
predictions = classifier(sentences)
# In[7]:
sentences[0]
# In[8]:
predictions[0]
# In[9]:
sentences[3]
# In[10]:
predictions[3]
# In[13]:


predictions


# In[14]:


sorted(predictions[0], key=lambda x: x["label"])


# In[17]:


import numpy as np

emotion_labels = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
isbn = []
emotion_scores = {label: [] for label in emotion_labels}

def calculate_max_emotion_scores(predictions):
    per_emotion_scores = {label: [] for label in emotion_labels}
    for prediction in predictions:
        sorted_predictions = sorted(prediction, key=lambda x: x["label"])
        for index, label in enumerate(emotion_labels):
            per_emotion_scores[label].append(sorted_predictions[index]["score"])
    return {label: np.max(scores) for label, scores in per_emotion_scores.items()}


# In[18]:


for i in range(10):
    isbn.append(books["isbn13"][i])
    sentences = books["description"][i].split(".")
    predictions = classifier(sentences)
    max_scores = calculate_max_emotion_scores(predictions)
    for label in emotion_labels:
        emotion_scores[label].append(max_scores[label])


# In[19]:


emotion_scores


# In[20]:


from tqdm import tqdm

emotion_labels = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
isbn = []
emotion_scores = {label: [] for label in emotion_labels}

for i in tqdm(range(len(books))):
    isbn.append(books["isbn13"][i])
    sentences = books["description"][i].split(".")
    predictions = classifier(sentences)
    max_scores = calculate_max_emotion_scores(predictions)
    for label in emotion_labels:
        emotion_scores[label].append(max_scores[label])


# In[25]:


emotions_df = pd.DataFrame(emotion_scores)
emotions_df["isbn13"] = isbn


# In[26]:


emotions_df


# In[27]:


books = pd.merge(books, emotions_df, on = "isbn13")


# In[28]:


books


# In[29]:


books.to_csv("books_with_emotions.csv", index = False)

