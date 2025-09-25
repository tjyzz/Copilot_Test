
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

def chat_with_llm(history):
    prompt = "\n".join(history) + "\nLLM:"
    response = generator(
        prompt,
        max_new_tokens=100,
        num_return_sequences=1,
        truncation=True,
        pad_token_id=generator.model.config.eos_token_id
    )
    return response[0]['generated_text'][len(prompt):].strip()

if __name__ == '__main__':
    print("Type 'exit' or 'quit' to end the conversation.")
    history = []
    while True:
        user_input = input("You: ")
        if user_input.lower() in {"exit", "quit"}:
            break
        history.append(f"You: {user_input}")
        llm_response = chat_with_llm(history)
        print("LLM:", llm_response)
        history.append(f"LLM: {llm_response}")
