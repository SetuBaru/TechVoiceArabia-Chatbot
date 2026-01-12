#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import io
import requests
from bs4 import BeautifulSoup
import openai
from openai import OpenAI
import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple, Set
import json
from dotenv import load_dotenv

# Set UTF-8 encoding for stdout and stderr to properly display Arabic text
# This ensures Arabic RTL text displays correctly in terminals
if hasattr(sys.stdout, 'buffer'):
    try:
        # Reconfigure stdout/stderr with UTF-8 encoding for proper Arabic display
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    except Exception:
        # If reconfiguration fails, continue anyway - terminal might already support UTF-8
        pass

# Load environment variables from .env file
load_dotenv()

BASE_URL = "https://techvoicearabia.com/wp-json/wp/v2/posts"
PER_PAGE = 100
CHUNK_SIZE = 500  # Characters per chunk
CHUNK_OVERLAP = 100  # Overlap between chunks

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def clean_html_arabic(html: str) -> str:
    """Remove HTML while preserving Arabic text and paragraph structure"""
    soup = BeautifulSoup(html, "html.parser")
    
    for tag in soup(["script", "style"]):
        tag.decompose()
    
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def fetch_all_articles():
    """Fetch all articles from WordPress site"""
    page = 1
    all_articles = []
    
    while True:
        print(f"📄 Fetching page {page}...")
        
        response = requests.get(
            BASE_URL,
            params={
                "per_page": PER_PAGE,
                "page": page,
                "_fields": "id,title,content,excerpt,link,date"
            },
            headers={"Accept": "application/json; charset=utf-8"},
            timeout=30
        )
        
        if response.status_code == 400:
            break
        
        response.raise_for_status()
        posts = response.json()
        
        if not posts:
            break
        
        for post in posts:
            article = {
                "id": post["id"],
                "title": clean_html_arabic(post["title"]["rendered"]),
                "content": clean_html_arabic(post["content"]["rendered"]),
                "excerpt": clean_html_arabic(post["excerpt"]["rendered"]),
                "url": post["link"],
                "date": post["date"],
            }
            all_articles.append(article)
        
        page += 1
    
    return all_articles


def get_existing_article_ids(chunks: List[Dict]) -> Set[int]:
    """Get set of article IDs that are already in the vector store"""
    return {chunk["article_id"] for chunk in chunks}


def fetch_new_articles(existing_ids: Set[int]) -> List[Dict]:
    """Fetch only articles that are not in the existing vector store"""
    print("🔍 Checking for new articles...")
    all_articles = fetch_all_articles()
    new_articles = [article for article in all_articles if article["id"] not in existing_ids]
    return new_articles


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        
        if end >= len(text):
            break
        
        start = end - overlap
    
    return chunks


def prepare_chunks(articles: List[Dict]) -> Tuple[List[Dict], List[str]]:
    """Prepare chunks from articles with metadata"""
    chunks = []
    chunk_texts = []
    
    for article in articles:
        # Combine title, excerpt, and content
        full_text = f"{article['title']}\n\n{article['excerpt']}\n\n{article['content']}"
        
        # Split into chunks
        text_chunks = chunk_text(full_text, CHUNK_SIZE, CHUNK_OVERLAP)
        
        for i, text_chunk in enumerate(text_chunks):
            chunk_metadata = {
                "article_id": article["id"],
                "title": article["title"],
                "url": article["url"],
                "date": article["date"],
                "chunk_index": i,
                "text": text_chunk
            }
            chunks.append(chunk_metadata)
            chunk_texts.append(text_chunk)
    
    return chunks, chunk_texts


def create_embeddings(texts: List[str]) -> np.ndarray:
    """Create embeddings using OpenAI"""
    print(f"🔮 Creating embeddings for {len(texts)} chunks...")
    embeddings = []
    
    # Process in batches to avoid rate limits
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"  Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}...")
        
        response = client.embeddings.create(
            model="text-embedding-3-small",  # Good for Arabic and cost-effective
            input=batch
        )
        
        batch_embeddings = [item.embedding for item in response.data]
        embeddings.extend(batch_embeddings)
    
    return np.array(embeddings).astype('float32')


def build_vector_store(chunks: List[Dict], chunk_texts: List[str]):
    """Build FAISS vector store"""
    print("🏗️  Building vector store...")
    
    # Create embeddings
    embeddings = create_embeddings(chunk_texts)
    dimension = embeddings.shape[1]
    
    # Create FAISS index
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    # Save index and chunks
    faiss.write_index(index, "vector_store.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    
    print(f"✅ Vector store created with {len(chunks)} chunks")
    return index, chunks


def update_vector_store(existing_index: faiss.Index, existing_chunks: List[Dict], new_chunks: List[Dict], new_chunk_texts: List[str]):
    """Incrementally add new chunks to existing vector store"""
    print(f"🔄 Updating vector store with {len(new_chunks)} new chunks...")
    
    # Create embeddings for new chunks
    new_embeddings = create_embeddings(new_chunk_texts)
    
    # Add new embeddings to existing index
    existing_index.add(new_embeddings)
    
    # Combine chunks
    all_chunks = existing_chunks + new_chunks
    
    # Save updated index and chunks
    faiss.write_index(existing_index, "vector_store.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)
    
    print(f"✅ Vector store updated. Total chunks: {len(all_chunks)}")
    return existing_index, all_chunks


def load_vector_store():
    """Load existing vector store"""
    if not os.path.exists("vector_store.index") or not os.path.exists("chunks.pkl"):
        return None, None
    
    index = faiss.read_index("vector_store.index")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    
    return index, chunks


def retrieve_relevant_chunks(query: str, index: faiss.Index, chunks: List[Dict], k: int = 5) -> List[Dict]:
    """Retrieve k most relevant chunks for a query"""
    # Create query embedding
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[query]
    )
    query_embedding = np.array([response.data[0].embedding]).astype('float32')
    
    # Search
    distances, indices = index.search(query_embedding, k)
    
    # Get relevant chunks
    relevant_chunks = [chunks[i] for i in indices[0]]
    return relevant_chunks


def generate_response(query: str, relevant_chunks: List[Dict]) -> str:
    """Generate response using OpenAI GPT"""
    # Build context from relevant chunks
    context_parts = []
    for chunk in relevant_chunks:
        context_parts.append(f"عنوان المقال: {chunk['title']}\nالمحتوى: {chunk['text']}\nالرابط: {chunk['url']}\n")
    
    context = "\n---\n".join(context_parts)
    
    # Create prompt in Arabic
    system_prompt = """أنت مساعد ذكي متخصص في موقع TechVoiceArabia. 
    مهمتك هي الإجابة على أسئلة المستخدمين بناءً على المقالات المتاحة.
    استخدم المعلومات من المقالات المقدمة للإجابة بدقة.
    إذا لم تجد المعلومات في المقالات، قل ذلك بوضوح.
    اكتب إجاباتك بالعربية."""
    
    user_prompt = f"""بناءً على المقالات التالية، أجب على السؤال:

المقالات:
{context}

السؤال: {query}

الإجابة:"""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",  # Cost-effective and good for Arabic
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7,
        max_tokens=1000
    )
    
    return response.choices[0].message.content


class RAGChatbot:
    def __init__(self, auto_update: bool = True):
        self.index = None
        self.chunks = None
        self.auto_update = auto_update
        self.load_or_build_index()
    
    def load_or_build_index(self):
        """Load existing index or build new one"""
        print("🔍 Checking for existing vector store...")
        self.index, self.chunks = load_vector_store()
        
        if self.index is None:
            print("📥 No existing vector store found. Fetching articles...")
            articles = fetch_all_articles()
            print(f"✅ Fetched {len(articles)} articles")
            
            print("✂️  Chunking articles...")
            chunks, chunk_texts = prepare_chunks(articles)
            print(f"✅ Created {len(chunks)} chunks")
            
            self.index, self.chunks = build_vector_store(chunks, chunk_texts)
        else:
            print(f"✅ Loaded existing vector store with {len(self.chunks)} chunks")
            
            # Check for new articles if auto_update is enabled
            if self.auto_update:
                self.update_index()
    
    def update_index(self):
        """Check for and add new articles to the vector store"""
        existing_ids = get_existing_article_ids(self.chunks)
        new_articles = fetch_new_articles(existing_ids)
        
        if new_articles:
            print(f"📰 Found {len(new_articles)} new articles!")
            print("✂️  Chunking new articles...")
            new_chunks, new_chunk_texts = prepare_chunks(new_articles)
            print(f"✅ Created {len(new_chunks)} new chunks")
            
            self.index, self.chunks = update_vector_store(
                self.index, self.chunks, new_chunks, new_chunk_texts
            )
        else:
            print("✅ No new articles found. Vector store is up to date.")
    
    def force_rebuild(self):
        """Force a complete rebuild of the vector store"""
        print("🔄 Force rebuilding vector store...")
        # Remove existing files
        if os.path.exists("vector_store.index"):
            os.remove("vector_store.index")
        if os.path.exists("chunks.pkl"):
            os.remove("chunks.pkl")
        
        # Rebuild
        articles = fetch_all_articles()
        print(f"✅ Fetched {len(articles)} articles")
        
        chunks, chunk_texts = prepare_chunks(articles)
        print(f"✅ Created {len(chunks)} chunks")
        
        self.index, self.chunks = build_vector_store(chunks, chunk_texts)
    
    def ask(self, question: str, k: int = 5) -> Dict:
        """Ask a question and get an answer"""
        if self.index is None or self.chunks is None:
            return {"error": "Vector store not initialized"}
        
        # Retrieve relevant chunks
        relevant_chunks = retrieve_relevant_chunks(question, self.index, self.chunks, k)
        
        # Generate response
        answer = generate_response(question, relevant_chunks)
        
        # Get sources
        sources = [
            {
                "title": chunk["title"],
                "url": chunk["url"]
            }
            for chunk in relevant_chunks
        ]
        
        return {
            "answer": answer,
            "sources": sources
        }


def main():
    """Main chat interface"""
    print("🤖 Initializing RAG Chatbot...")
    chatbot = RAGChatbot(auto_update=True)  # Set to False to disable auto-update
    
    print("\n" + "="*50)
    print("مرحباً! أنا مساعد TechVoiceArabia")
    print("اكتب 'خروج' للإنهاء")
    print("اكتب 'تحديث' للتحقق من المقالات الجديدة")
    print("اكتب 'إعادة بناء' لإعادة بناء الفهرس بالكامل")
    print("="*50 + "\n")
    
    while True:
        question = input("سؤالك: ").strip()
        
        if question.lower() in ['خروج', 'exit', 'quit']:
            print("👋 مع السلامة!")
            break
        
        if question.lower() in ['تحديث', 'update']:
            chatbot.update_index()
            continue
        
        if question.lower() in ['إعادة بناء', 'rebuild']:
            confirm = input("⚠️  هل أنت متأكد؟ سيتم حذف الفهرس الحالي وإعادة بنائه. (نعم/لا): ")
            if confirm.lower() in ['نعم', 'yes', 'y']:
                chatbot.force_rebuild()
            continue
        
        if not question:
            continue
        
        print("\n🤔 جاري البحث...")
        result = chatbot.ask(question)
        
        if "error" in result:
            print(f"❌ خطأ: {result['error']}")
        else:
            print(f"\n💬 الإجابة:\n{result['answer']}\n")
            print("📚 المصادر:")
            for i, source in enumerate(result['sources'], 1):
                print(f"  {i}. {source['title']}")
                print(f"     {source['url']}")
        
        print("\n" + "-"*50 + "\n")


if __name__ == "__main__":
    main()
