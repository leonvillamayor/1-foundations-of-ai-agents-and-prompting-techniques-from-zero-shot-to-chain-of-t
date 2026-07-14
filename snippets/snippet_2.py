from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class LeadInfo(BaseModel):
    name: str = Field(description="Nombre del lead")
    company: str | None = Field(description="Empresa si la menciona")
    intent: str = Field(description="alta | media | baja")

llm = ChatOpenAI(model="gpt-4.1-mini").with_structured_output(LeadInfo)
result = llm.invoke("Hola, soy Marta de Acme, quiero una demo esta semana")
print(result.intent)  # "alta"