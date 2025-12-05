import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def chat_with_groq(prompt: str):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # supported and stable model
        messages=[
            {"role": "system", "content": "You are a smart Retail Operations AI assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    
    # NEW Groq SDK format — FIXED
    return response.choices[0].message.content
