from langchain_ollama.llms  import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2")


template = """
    You are a helpful assistant that can answer questions about a pizza restaurant.

    Here are some relevant reviews : {reviews}

    Here is the question : {question}
    """

prompt = ChatPromptTemplate.from_template (template)

chain = prompt | model

while True:
    print("\n\n--------------------------------")
    question = input("Enter a question: ")
    print("\n\n")
    if question == "exit":
        break
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)
