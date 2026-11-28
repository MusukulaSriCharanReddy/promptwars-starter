import os
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai

load_dotenv()
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class PromptRequest(BaseModel):
    prompt: str
    use_n8n: bool = True

@app.post("/api/run")
def run_agent(req: PromptRequest):
    if req.use_n8n and os.getenv("N8N_WEBHOOK_URL"):
        res = requests.post(
            os.getenv("N8N_WEBHOOK_URL"),
            json={"prompt": req.prompt},
            timeout=30,
        )
        return res.json()

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=req.prompt,
    )
    return {"reply": response.text}