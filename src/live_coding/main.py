from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv
from google.genai import types
import os

load_dotenv()


key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=key)




# assuming these are chunks created and saved into redis, redisseach has vector and semactic search features.


# these chunks are supposed to use a chunk strategy like fixed token.
# using bm25 for getting relevant documents
chunks = [
    "BEON.tech mission is to place the brightest tech talent in the most disruptive and innovative U.S. companies.",
    "BEON.tech offer IT staff augmentation services for every modern tech need, from backend and frontend to AI, machine learning, DevOps and QA.",
    "At BEON.tech, building software means far more than just filling roles — it's about creating strong relationships, empowering careers and helping people grow."
]

import math

def bm25_search(query, documents, k1=1.5, b=0.75):
    docs = [doc.lower().split() for doc in documents]
    terms = query.lower().split()

    n = len(docs)
    avgdl = sum(len(doc) for doc in docs) / n

    scores = []

    for i, doc in enumerate(docs):
        score = 0

        for term in terms:
            tf = doc.count(term)
            df = sum(term in d for d in docs)

            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))

            score += idf * (tf * (k1 + 1)) / (
                tf + k1 * (1 - b + b * len(doc) / avgdl)
            )

        scores.append((documents[i], score))

    return sorted(scores, key=lambda x: x[1], reverse=True)
    
class Message(BaseModel):
    message: str
    role: str


api = FastAPI()


@api.get("/")
def home():
    return {
        "Hello": "world"
    }

system_prompt = "You are an expert in information retrieval."
"Context: you will get some docs related to the BEON, you are in a live coding session!"
"Task: You only goal is to response the best you can based on your knowledge base of BEON"
"Output: you can response in english using simple language"
"Constraints: You are not allowed to response questions that are not related to Beon, if you get any question that is not related, decline to response."

@api.post("/chat", response_model=Message)
def chat(message: Message):
    # connection wit the llm goes here 
    docs = bm25_search(message.message, chunks)
    final_docs = [d[0] for d in docs]
    final_docs = ", ".join(final_docs)
    print(final_docs)
    input = f"This is the user query = {message.message}, these are the relevant documents: {final_docs}"
    response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents=input,
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.2
    )
)
    
    return Message(
        message=response.text, role="user"
    )