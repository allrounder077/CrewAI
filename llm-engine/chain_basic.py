from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# 1. Model
llm = OllamaLLM(model="qwen2.5:14b")

# 2. Prompt now includes a placeholder for chat history
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior game automation engineer. Answer concisely and technically."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

# 3. Manual memory — just a list we append to
chat_history = []

def chat(question):
    response = chain.invoke({
        "history": chat_history,
        "question": question
    })
    # Store both sides of the conversation
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response))
    return response

# 4. Multi-turn conversation
print("=== Turn 1 ===")
print(chat("What is Gauntlet in Unreal Engine 5?"))

print("\n=== Turn 2 ===")
print(chat("How would I extend it to test UI elements specifically?"))

print("\n=== Turn 3 ===")
print(chat("Summarise what we just discussed in 2 bullet points"))