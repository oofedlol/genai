# Install:
# pip install langchain langchain-community langchain-core
# pip install wikipedia pydantic

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_community.llms import Cohere
from pydantic import BaseModel, Field
import wikipedia
import os

# -----------------------------------
# Cohere API Key
# -----------------------------------
os.environ["COHERE_API_KEY"] = "YOUR_API_KEY"

# -----------------------------------
# Get Institution Name
# -----------------------------------
institution = input("Enter Institution Name: ")

# -----------------------------------
# Fetch Wikipedia Content
# -----------------------------------
wiki_text = wikipedia.summary(institution, sentences=10)

# -----------------------------------
# Pydantic Schema
# -----------------------------------
class InstitutionInfo(BaseModel):
    founder: str = Field(description="Founder of the institution")
    founded_year: str = Field(description="Year founded")
    branches: str = Field(description="Current branches/campuses")
    employees: str = Field(description="Number of employees")
    summary: str = Field(description="4-line summary")

# -----------------------------------
# Output Parser
# -----------------------------------
parser = PydanticOutputParser(pydantic_object=InstitutionInfo)

# -----------------------------------
# Prompt Template
# -----------------------------------
template = """
Extract the following details from the text.

Text:
{data}

{format_instructions}
"""

prompt = PromptTemplate(
    template=template,
    input_variables=["data"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

final_prompt = prompt.format(data=wiki_text)

# -----------------------------------
# Load LLM
# -----------------------------------
llm = Cohere(model="command", temperature=0)

# -----------------------------------
# Invoke Chain
# -----------------------------------
response = llm.invoke(final_prompt)

# -----------------------------------
# Parse Output
# -----------------------------------
result = parser.parse(response)

# -----------------------------------
# Display Result
# -----------------------------------
print("\nInstitution Details:\n")

print("Founder       :", result.founder)
print("Founded Year  :", result.founded_year)
print("Branches      :", result.branches)
print("Employees     :", result.employees)
print("Summary       :", result.summary)
# Split
