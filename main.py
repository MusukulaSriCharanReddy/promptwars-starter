import os
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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

@app.get("/")
def serve_home():
    return FileResponse("static/index.html")

@app.post("/api/run")
def run_agent(req: PromptRequest):
    if req.use_n8n:
        webhook_url = os.getenv("N8N_WEBHOOK_URL")
        if not webhook_url:
            raise HTTPException(status_code=500, detail="N8N_WEBHOOK_URL is not set in Vercel.")
        try:
            res = requests.post(
                webhook_url,
                json={"prompt": req.prompt},
                timeout=180,
            )
            if not res.ok:
                raise HTTPException(
                    status_code=res.status_code,
                    detail=f"n8n error ({res.status_code}): {res.text}",
                )
            if not res.text.strip():
                raise HTTPException(
                    status_code=502,
                    detail="n8n returned an empty body. Check Webhook 'Respond' mode and Respond to Webhook node.",
                )
            return res.json()
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"n8n request failed: {str(e)}")

    try:
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=req.prompt,
        )
        return {"reply": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini SDK failed: {str(e)}")