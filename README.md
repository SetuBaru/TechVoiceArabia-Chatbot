# TechVoiceArabia RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions based on articles from techvoicearabia.com using OpenAI API.

## Features

- ✅ Fetches all articles from the WordPress site
- ✅ Chunks articles for better retrieval
- ✅ Uses OpenAI embeddings (text-embedding-3-small) optimized for Arabic
- ✅ FAISS vector store for fast similarity search
- ✅ Retrieves relevant chunks based on user questions
- ✅ Uses GPT-4o-mini for generating Arabic responses
- ✅ Shows sources (article titles and URLs)
- ✅ Saves vector store to disk (no need to rebuild each time)
- ✅ REST API for WordPress integration
- ✅ Automatic updates when new articles are published

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set your OpenAI API key:**
   
   Edit the `.env` file and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your-actual-api-key-here
   ```
   
   The `.env` file is already created - just replace `your-openai-api-key-here` with your actual API key.

## Usage

### Option 1: Command Line Interface

Run the chatbot in interactive mode:
```bash
python main.py
```

Or with explicit UTF-8 encoding:
```bash
PYTHONIOENCODING=utf-8 python main.py
```

When you run the chatbot:
- First run will fetch all articles and create embeddings (may take a few minutes)
- Subsequent runs will load the saved vector store
- Type your questions in Arabic
- Type 'خروج', 'exit', or 'quit' to exit
- Type 'تحديث' or 'update' to manually check for new articles
- Type 'إعادة بناء' or 'rebuild' to force rebuild the entire index

### Option 2: REST API (for WordPress Integration)

Start the API server:
```bash
python api.py
```

Or using uvicorn directly:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

#### API Endpoints

- **POST `/ask`** - Ask a question
  ```json
  {
    "question": "ما هي آخر الأخبار التقنية؟",
    "k": 5
  }
  ```
  
  Response:
  ```json
  {
    "answer": "الإجابة...",
    "sources": [
      {
        "title": "عنوان المقال",
        "url": "https://techvoicearabia.com/..."
      }
    ],
    "success": true
  }
  ```

- **POST `/update`** - Update vector store with new articles
  ```json
  {
    "message": "Vector store updated successfully",
    "new_articles_count": 5,
    "success": true
  }
  ```

- **POST `/rebuild`** - Force rebuild entire vector store
  ⚠️ Warning: This will delete and rebuild everything (takes time and costs API credits)

- **GET `/health`** - Health check
  ```json
  {
    "status": "healthy",
    "ready": true,
    "vector_store_loaded": true
  }
  ```

- **GET `/status`** - Get chatbot status
  ```json
  {
    "status": "ready",
    "total_chunks": 5000,
    "vector_store_exists": true,
    "success": true
  }
  ```

- **GET `/docs`** - Interactive API documentation (Swagger UI)
- **GET `/redoc`** - Alternative API documentation (ReDoc)

#### WordPress Integration Example

Add this JavaScript to your WordPress site:

```javascript
async function askChatbot(question) {
    const response = await fetch('http://your-api-server:8000/ask', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            question: question,
            k: 5
        })
    });
    
    const data = await response.json();
    return data;
}

// Usage
askChatbot('ما هي آخر الأخبار؟').then(result => {
    console.log(result.answer);
    console.log(result.sources);
});
```

#### CORS Configuration

The API is configured to allow requests from:
- `https://techvoicearabia.com`
- `http://localhost:8000` (for development)
- `http://localhost:3000` (for development)
- `*` (for development - **restrict in production**)

To restrict CORS in production, edit `api.py` and update the `allow_origins` list in the CORS middleware.

## Environment Variables

You can set these in your `.env` file:

- `OPENAI_API_KEY` - Your OpenAI API key (required)
- `PORT` - API server port (default: 8000)
- `HOST` - API server host (default: 0.0.0.0)

## Notes

- The first run will cost some OpenAI API credits for creating embeddings
- Vector store files (`vector_store.index` and `chunks.pkl`) are saved locally
- The chatbot uses GPT-4o-mini for cost-effectiveness while maintaining good Arabic language support
- The API automatically checks for new articles on startup (can be disabled)
- For production deployment, consider using a process manager like `systemd`, `supervisor`, or `pm2`