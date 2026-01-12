#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FastAPI REST API for TechVoiceArabia RAG Chatbot
This API can be integrated with WordPress sites
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List
import os
from dotenv import load_dotenv

# Import the chatbot class from main.py
from main import RAGChatbot

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="TechVoiceArabia RAG Chatbot API",
    description="REST API for the TechVoiceArabia RAG Chatbot - Answers questions based on website articles",
    version="1.0.0"
)

# Configure CORS for WordPress integration
# Update allowed_origins with your WordPress site URL
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://techvoicearabia.com",
        "http://localhost:8000",
        "http://localhost:3000",
        "*"  # For development - restrict in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize chatbot instance (singleton)
chatbot_instance = None

def get_chatbot() -> RAGChatbot:
    """Get or create chatbot instance"""
    global chatbot_instance
    if chatbot_instance is None:
        chatbot_instance = RAGChatbot(auto_update=False)  # Disable auto-update on startup for API
    return chatbot_instance


# Request/Response Models
class QuestionRequest(BaseModel):
    question: str = Field(..., description="The question to ask in Arabic or English")
    k: Optional[int] = Field(5, ge=1, le=20, description="Number of relevant chunks to retrieve (1-20)")


class QuestionResponse(BaseModel):
    answer: str = Field(..., description="The answer to the question")
    sources: List[dict] = Field(..., description="List of source articles with title and URL")
    success: bool = Field(True, description="Whether the request was successful")


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Error message")
    success: bool = Field(False, description="Whether the request was successful")


class UpdateResponse(BaseModel):
    message: str = Field(..., description="Update status message")
    new_articles_count: int = Field(0, description="Number of new articles added")
    success: bool = Field(True, description="Whether the update was successful")


class StatusResponse(BaseModel):
    status: str = Field(..., description="Status of the chatbot")
    total_chunks: int = Field(..., description="Total number of chunks in the vector store")
    vector_store_exists: bool = Field(..., description="Whether vector store exists")
    success: bool = Field(True, description="Whether the request was successful")


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint - API information"""
    return {
        "name": "TechVoiceArabia RAG Chatbot API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "ask": "POST /ask - Ask a question",
            "update": "POST /update - Update the vector store with new articles",
            "rebuild": "POST /rebuild - Force rebuild the entire vector store",
            "health": "GET /health - Health check",
            "status": "GET /status - Get chatbot status",
            "docs": "GET /docs - API documentation"
        }
    }


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question to the chatbot
    
    - **question**: The question to ask (in Arabic or English)
    - **k**: Number of relevant chunks to retrieve (default: 5, max: 20)
    
    Returns the answer and source articles
    """
    try:
        chatbot = get_chatbot()
        
        if not request.question or not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        result = chatbot.ask(request.question.strip(), k=request.k)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
        
        return QuestionResponse(
            answer=result["answer"],
            sources=result["sources"],
            success=True
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/update", response_model=UpdateResponse)
async def update_index():
    """
    Manually update the vector store with new articles from the website
    
    This will check for new articles and add them to the existing vector store
    """
    try:
        chatbot = get_chatbot()
        
        # Get current chunk count
        current_count = len(chatbot.chunks) if chatbot.chunks else 0
        
        # Update index
        chatbot.update_index()
        
        # Get new chunk count
        new_count = len(chatbot.chunks) if chatbot.chunks else 0
        new_articles_count = new_count - current_count
        
        return UpdateResponse(
            message="Vector store updated successfully" if new_articles_count > 0 else "No new articles found",
            new_articles_count=new_articles_count,
            success=True
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update index: {str(e)}")


@app.post("/rebuild", response_model=UpdateResponse)
async def rebuild_index():
    """
    Force rebuild the entire vector store from scratch
    
    ⚠️ Warning: This will delete the existing vector store and rebuild it completely.
    This operation may take several minutes and will use OpenAI API credits.
    """
    try:
        chatbot = get_chatbot()
        
        # Force rebuild
        chatbot.force_rebuild()
        
        new_count = len(chatbot.chunks) if chatbot.chunks else 0
        
        return UpdateResponse(
            message="Vector store rebuilt successfully",
            new_articles_count=new_count,
            success=True
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to rebuild index: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        chatbot = get_chatbot()
        is_ready = chatbot.index is not None and chatbot.chunks is not None
        
        return {
            "status": "healthy" if is_ready else "initializing",
            "ready": is_ready,
            "vector_store_loaded": is_ready
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "ready": False,
            "error": str(e)
        }


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get the current status of the chatbot"""
    try:
        chatbot = get_chatbot()
        
        total_chunks = len(chatbot.chunks) if chatbot.chunks else 0
        vector_store_exists = chatbot.index is not None and chatbot.chunks is not None
        
        status = "ready" if vector_store_exists else "not_initialized"
        
        return StatusResponse(
            status=status,
            total_chunks=total_chunks,
            vector_store_exists=vector_store_exists,
            success=True
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get status: {str(e)}")


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "success": False
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    # Get port from environment variable or default to 8000
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    print(f"🚀 Starting TechVoiceArabia RAG Chatbot API on {host}:{port}")
    print(f"📚 API Documentation available at http://{host}:{port}/docs")
    
    uvicorn.run(
        "api:app",
        host=host,
        port=port,
        reload=True,  # Auto-reload on code changes (disable in production)
        log_level="info"
    )
