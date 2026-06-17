#pip -q install langchain langchain-cohere cohere wikipedia-api

from langchain_core.prompts import PromptTemplate
from langchain_cohere import ChatCohere
from pydantic import BaseModel
from typing import Optional
import wikipediaapi

COHERE_API_KEY=""
llm=None
if COHERE_API_KEY:
    llm=ChatCohere(
        cohere_api_key=COHERE_API_KEY,
        model="command-a-03-2025")

def fetchipc():
    wiki=wikipediaapi.Wikipedia(
        user_agent="InstitutionParser/1.0",
        language='en')
    page=wiki.page("Indian Penal Code")
    if not page.exists():
        raise ValueError("Page 'Indian Penal Code' not found on Wikipedia.")
    return page.summary

ipc_content=fetchipc()

class ipcres(BaseModel):
    section:Optional[str]
    explanation:Optional[str]

prompt=PromptTemplate(
    input_variables=["content","question"],
    template="""
    You are an expert legal assistant for the Indian Penal Code (IPC).
    Use the following reference content:{content}
    
    User Question: {question}
    Respond strictly in this format:
    Section:<section number or name>
    Explanation:<brief explanation of the section>
    """
)

def getres(question:str)->ipcres:
    if llm is None:
        raise ValueError("COHERE_API_KEY is empty. Set it before invoking the model.")
    formatted_prompt=prompt.format(content=ipc_content, question=question)
    res=llm.invoke(formatted_prompt)
    output=res.content
    section=None
    explanation=output

    if "Section:" in output:
        parts=output.split("Explanation:")
        section_part=parts[0]
        explanation_part=parts[1] if len(parts) > 1 else ""
        section=section_part.replace("Section:", "").strip()
        explanation=explanation_part.strip()
    return ipcres(
        section=section,
        explanation=explanation)

if _name=="main_":
    print("\n IPC Chatbot")

    while True:
        question=input("You:")

        if question.lower()=="exit":
            print("Exiting")
            break
        try:
            result=getres(question)
            print("\n Section:",result.section or "NA")
            print("Explanation:",result.explanation, "\n")

        except Exception as e:
            print("Error:",e)
