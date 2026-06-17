#pip install -U langchain cohere langchain-community

from langchain_core.prompts import PromptTemplate
from langchain_cohere import ChatCohere

path="Teaching.txt"

try:
    with open(path, 'r') as file:
        content = file.read()
        print(content)
except FileNotFoundError:
    print(f"File '{path}' not found.")
    exit()

COHERE_API_KEY=""
llm=ChatCohere(
    cohere_api_key=COHERE_API_KEY,
    model="command-a-03-2025")

template="""
You are an AI Assistant.
Read the following text and provide:
1. A summary of the text.
2. Three Key points.
3. Sentimet of the text (positive, negative, neutral).
Text: {content}
"""

prompt=PromptTemplate(input_variables=["content"], template=template)
formatted_prompt=prompt.format(content=content)

if not COHERE_API_KEY:
    print("COHERE_API_KEY is empty. Set it before invoking the model.")
else:
    try:
        res=llm.invoke(formatted_prompt)
        print(res)
    except Exception as e:
        print("An error occurred while invoking the language model:", str(e))
