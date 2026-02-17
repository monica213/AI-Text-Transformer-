import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize Model
model = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

# Create Prompt Template
prompt = PromptTemplate(
    input_variables=["paragraph"],
    template="""
You are an AI text transformation assistant.

Given the following paragraph:

{paragraph}

Perform the following tasks:
1. Provide a short summary (3-4 lines).
2. Detect the tone (Formal / Casual / Technical).
3. Provide an improved version of the paragraph.

Return output in plain text format:

Summary:
...

Tone:
...

Improved Version:
...
"""
)

# Output Parser
parser = StrOutputParser()

# Create Chain
chain = prompt | model | parser

# User Input
user_input = input("Enter a paragraph:\n")

# Invoke Chain
result = chain.invoke({"paragraph": user_input})

print("\n===== OUTPUT =====\n")
print(result)

