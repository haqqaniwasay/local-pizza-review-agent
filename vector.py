from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv") # READING THE DATA

embeddings = OllamaEmbeddings(model="mxbai-embed-large") # EMBEDDING MODEL

db_location = "./chroma_langchain_db" # DB LOCATION

add_documents = not os.path.exists(db_location) # IF DB LOC NOT EXISTS

if add_documents: # IF DB LOC NOT EXISTS
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + " " + row["Review"],
            metadata={"rating": row["Rating"],"date": row["Date"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)

# CREATING THE VECTOR STORE
vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)


if add_documents: # IF DB LOC NOT EXISTS
    vector_store.add_documents(documents=documents, ids=ids)


# CREATING THE RETRIEVER
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5} # LOOKING FOR 5 RELEVANT REVIEWS   
)