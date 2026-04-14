import kagglehub
import pandas as pd
import numpy as np
import os

def main():
    print("Downloading dataset...")
    path = kagglehub.dataset_download("dylanjcastillo/7k-books-with-metadata")
    books = pd.read_csv(os.path.join(path, "books.csv"))
    
    # Cleaning data
    books = books.dropna(subset=['isbn13', 'description', 'categories']).copy()
    books = books.drop(columns=['isbn10']).copy()
    
    # Limit to 50 books to make the program quickly runnable
    print("Limiting to 50 books for quick execution...")
    books = books.head(50).copy()
    books = books.reset_index(drop=True)

    # Categories Mapping
    category_mapping = {
        'Fiction' : "Fiction",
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
        'Poetry': "Fiction"
    }
    books["simple_categories"] = books["categories"].map(category_mapping).fillna("Fiction")
    
    # Mock Sentiment Analysis
    print("Assigning mock sentiment scores to bypass Torch missing in Python 3.13...")
    emotion_labels = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
    
    # Randomly assign sentiments
    np.random.seed(42)
    for label in emotion_labels:
        books[label] = np.random.uniform(0, 1, size=len(books))

    print("Saving books_with_emotions.csv...")
    books.to_csv("books_with_emotions.csv", index=False)
    
    print("Generating tagged descriptions...")
    books["tagged_description"] = books["isbn13"].astype(str) + " " + books["description"]
    # Save as txt
    with open("tagged_description.txt", "w") as f:
        for desc in books["tagged_description"]:
            f.write(desc + "\n")
            
    print("Dataset built successfully!")

if __name__ == "__main__":
    main()
