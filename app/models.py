"""Azure OpenAI when configured; otherwise a simple offline stand-in for trying the code."""
import hashlib
import math
import os
import re

from dotenv import load_dotenv

load_dotenv()
STOPWORDS = set("a an and are as at be by did do does for from how in is it of on or the to was were what which who with".split())


def azure_configured() -> bool:
    return all(os.getenv(k) for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY",
                                      "AZURE_OPENAI_CHAT_DEPLOYMENT", "AZURE_OPENAI_EMBED_DEPLOYMENT"))


class HashEmbeddings:
    """Word-overlap vectors. Not a real language model."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 1024
        for word in set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS:
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 1024] += 1
        length = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / length for v in vector]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def embeddings():
    if not azure_configured():
        return HashEmbeddings()
    from langchain_openai import AzureOpenAIEmbeddings
    return AzureOpenAIEmbeddings(azure_deployment=os.environ["AZURE_OPENAI_EMBED_DEPLOYMENT"],
                                 api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))


def chat_model():
    if not azure_configured():
        return None
    from langchain_openai import AzureChatOpenAI
    return AzureChatOpenAI(azure_deployment=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"],
                           api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"), temperature=0)
