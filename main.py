import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel, Field

app = FastAPI(title="AFG AI Global API", version="0.1.0")

# Allow requests from the published AFG AI Global website.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://wapadaarwapadaar-coder.github.io",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)

@app.get("/")
def health_check():
    return {"status": "ok", "app": "AFG AI Global"}

@app.post("/chat")
def chat(request: ChatRequest):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="The AI service is not configured yet. Add OPENAI_API_KEY on the server.",
        )

    try:
        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model="gpt-4.1-mini",
            instructions=(
                "You are AFG AI Global, a helpful multilingual assistant. "
                "Reply in the same language as the user's message when possible. "
                "Be clear, respectful, and accurate."
            ),
            input=request.message,
        )
        return {"reply": response.output_text}
    except Exception:
        # Avoid returning secret or internal server details to the website.
        raise HTTPException(
            status_code=502,
            detail="The AI service could not complete the request. Please try again later.",
        )
