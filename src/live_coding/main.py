from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()


key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=key)


class Message(BaseModel):
    message: str
    role: str


api = FastAPI()


@api.get("/")
def home():
    return {
        "Hello": "world"
    }


@api.post("/chat", response_model=Message)
def chat(message: Message):
    # connection wit the llm goes here 
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=message.message
    )
    print(interaction)
    return Message(
        message="hello", role="user"
    )