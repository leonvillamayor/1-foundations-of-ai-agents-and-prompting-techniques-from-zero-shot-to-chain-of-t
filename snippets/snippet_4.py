from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

# Sin CoT
respuesta_directa = llm.invoke(
    "Si tengo 3 cajas con 8 manzanas cada una y regalo 5, ¿cuántas me quedan?"
)

# Con CoT
respuesta_con_cot = llm.invoke(
    "Si tengo 3 cajas con 8 manzanas cada una y regalo 5, ¿cuántas me quedan?\n"
    "Piensa paso a paso antes de responder."
)