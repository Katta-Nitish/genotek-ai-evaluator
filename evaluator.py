import json
from typing import Literal
from pydantic import BaseModel, Field
from llama_index.llms.ollama import Ollama
from llama_index.core.output_parsers import PydanticOutputParser
from llama_index.core.prompts import PromptTemplate
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading local models... (this might take a few seconds)")
llm = Ollama(model="deepseek-r1:8b", request_timeout=120.0)
embedder = SentenceTransformer('all-MiniLM-L6-v2') # Tiny, blazing fast local model

class CandidateEvaluation(BaseModel):
    score_out_of_100: int = Field(description="Score based on technical grit and real problem-solving.")
    tier: Literal['Fast-Track', 'Standard', 'Review', 'Reject'] = Field(description="The exact tier to place this applicant in.")
    reasoning: str = Field(description="A brutal, honest 1-sentence explanation of why they got this score.")

parser = PydanticOutputParser(CandidateEvaluation)
json_rules = parser.get_format_string()

prompt_template = """
You are a ruthless technical recruiter for GenoTek. Grade this candidate's answer.
We want real engineers who build things, not talkers.
Give high scores for mentioning specific errors, frameworks, workarounds, or metrics.
Give low scores and automatically 'Reject' if they use generic buzzwords like 'synergy', 'delve', or 'tapestry'.

Candidate Answer:
{applicant_text}

Return your evaluation ONLY in this exact JSON format:
{json_rules}
"""
prompt = PromptTemplate(prompt_template)

generic_ai_baseline = "In today's rapidly evolving digital landscape, I leverage cutting-edge technologies to drive scalable solutions and synergize cross-functional paradigms for optimal outcomes."

def check_ai_similarity(text_to_check):
    embeddings = embedder.encode([text_to_check, generic_ai_baseline])
    
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    
    return round(similarity * 100, 2)

def grade_applicant(name, applicant_text):
    print(f"\n=============================================")
    print(f"Evaluating: {name}")
    print(f"=============================================")
    
    ai_match_percent = check_ai_similarity(applicant_text)
    print(f"[SYSTEM FLAG] Similarity to generic AI baseline: {ai_match_percent}%")
    
    if ai_match_percent > 65.0:
         print("[WARNING] High probability of copy-pasted ChatGPT text!")
    
    print("\nGenerating LLM evaluation...")
    formatted_prompt = prompt.format(
        applicant_text=applicant_text, 
        json_rules=json_rules
    )
    
    response = llm.complete(formatted_prompt)
    
    try:
        parsed_result = parser.parse(response.text)
        print(json.dumps(parsed_result.model_dump(), indent=2))
    except Exception as e:
        print("Failed to format JSON. Raw LLM output was:")
        print(response.text)

if __name__ == "__main__":
    
    applicant_1 = "I am a proactive team player who utilizes AI to revolutionize workflows. By delving into the robust ecosystem, I aim to foster dynamic innovations that transcend traditional boundaries and elevate the tapestry of our project."
    
    applicant_2 = "I built a web scraper for a client using Playwright, but it kept getting blocked by Cloudflare. I had to pivot and route my requests through a proxy pool while injecting randomized user-agent headers. It was a messy workaround, but it got the server uptime to 98%."

    grade_applicant("Applicant 1 (The Spammer)", applicant_1)
    grade_applicant("Applicant 2 (The Real Coder)", applicant_2)