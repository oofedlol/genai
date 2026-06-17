#pip install -U langchain cohere langchain-community

import cohere
from langchain_core.prompts import PromptTemplate

print("Enter API Key")
api_key = input()

co = cohere.Client(api_key)

text = """
Artificial Intelligence is transforming industries like healthcare and education.
It helps in automation, decision making and improves efficiency.
However, it also raises ethical concerns.
"""

template = """
Summarize the following text.
Give 3 key points.
Tell sentiment (Positive/Negative/Neutral).

Text:
{text}
"""

prompt = PromptTemplate.from_template(template)

final_prompt = prompt.format(text=text)

response = co.chat(
    model="command-r-plus",
    message=final_prompt
)

print("\nOutput:\n")
print(response.text)