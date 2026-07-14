def react_loop(llm, tools, user_query, max_steps=8):
    messages = [{"role": "user", "content": user_query}]
    for _ in range(max_steps):
        # Think + Act: el LLM decide si llamar a una tool o responder
        response = llm.invoke(messages, tools=tools)
        if not response.tool_calls:          # decidió parar
            return response.content
        # Observe: ejecutamos la tool y añadimos el resultado a la conversación
        for call in response.tool_calls:
            result = tools[call.name].invoke(call.args)
            messages.append(tool_result_message(call.id, result))
    return response.content