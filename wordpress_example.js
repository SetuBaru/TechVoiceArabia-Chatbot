/**
 * WordPress Integration Example for TechVoiceArabia RAG Chatbot API
 * 
 * Add this JavaScript to your WordPress theme or plugin
 * Update the API_URL to match your API server address
 */

const API_URL = 'http://your-api-server:8000'; // Update this with your API server URL

/**
 * Ask a question to the chatbot
 * @param {string} question - The question to ask
 * @param {number} k - Number of relevant chunks to retrieve (default: 5)
 * @returns {Promise<Object>} Response with answer and sources
 */
async function askChatbot(question, k = 5) {
    try {
        const response = await fetch(`${API_URL}/ask`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                question: question,
                k: k
            })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        return data;
    } catch (error) {
        console.error('Error asking chatbot:', error);
        return {
            success: false,
            error: error.message,
            answer: 'عذراً، حدث خطأ في الاتصال بالخادم.',
            sources: []
        };
    }
}

/**
 * Example: Simple chat interface
 */
function createChatInterface() {
    const chatContainer = document.createElement('div');
    chatContainer.id = 'chatbot-container';
    chatContainer.innerHTML = `
        <div id="chatbot-messages"></div>
        <div id="chatbot-input-container">
            <input type="text" id="chatbot-input" placeholder="اكتب سؤالك هنا...">
            <button id="chatbot-send">إرسال</button>
        </div>
    `;
    
    document.body.appendChild(chatContainer);
    
    const input = document.getElementById('chatbot-input');
    const sendButton = document.getElementById('chatbot-send');
    const messagesContainer = document.getElementById('chatbot-messages');
    
    function addMessage(text, isUser = false) {
        const messageDiv = document.createElement('div');
        messageDiv.className = isUser ? 'user-message' : 'bot-message';
        messageDiv.textContent = text;
        messagesContainer.appendChild(messageDiv);
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }
    
    async function sendMessage() {
        const question = input.value.trim();
        if (!question) return;
        
        addMessage(question, true);
        input.value = '';
        
        // Show loading indicator
        const loadingDiv = document.createElement('div');
        loadingDiv.className = 'bot-message loading';
        loadingDiv.textContent = 'جاري البحث...';
        messagesContainer.appendChild(loadingDiv);
        
        const result = await askChatbot(question);
        
        // Remove loading indicator
        messagesContainer.removeChild(loadingDiv);
        
        if (result.success) {
            addMessage(result.answer);
            
            // Add sources
            if (result.sources && result.sources.length > 0) {
                const sourcesDiv = document.createElement('div');
                sourcesDiv.className = 'sources';
                sourcesDiv.innerHTML = '<strong>المصادر:</strong><ul>' +
                    result.sources.map(s => `<li><a href="${s.url}" target="_blank">${s.title}</a></li>`).join('') +
                    '</ul>';
                messagesContainer.appendChild(sourcesDiv);
            }
        } else {
            addMessage(result.answer || 'عذراً، حدث خطأ.');
        }
    }
    
    sendButton.addEventListener('click', sendMessage);
    input.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            sendMessage();
        }
    });
}

/**
 * Example: Add chatbot button to WordPress page
 */
function addChatbotButton() {
    const button = document.createElement('button');
    button.id = 'chatbot-toggle';
    button.textContent = '💬 مساعد TechVoiceArabia';
    button.style.cssText = `
        position: fixed;
        bottom: 20px;
        left: 20px;
        padding: 15px 20px;
        background: #0073aa;
        color: white;
        border: none;
        border-radius: 25px;
        cursor: pointer;
        box-shadow: 0 2px 10px rgba(0,0,0,0.2);
        z-index: 9999;
    `;
    
    let chatVisible = false;
    
    button.addEventListener('click', () => {
        if (!chatVisible) {
            createChatInterface();
            chatVisible = true;
            button.textContent = '✕ إغلاق';
        } else {
            const container = document.getElementById('chatbot-container');
            if (container) {
                container.remove();
            }
            chatVisible = false;
            button.textContent = '💬 مساعد TechVoiceArabia';
        }
    });
    
    document.body.appendChild(button);
}

// Initialize when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', addChatbotButton);
} else {
    addChatbotButton();
}
