"""
NiceGUI interface for the RAG Document QA Chatbot.
Provides streaming chat interface with PDF upload functionality.
"""

import asyncio
import json
import logging
import os
from typing import Optional

import httpx
from dotenv import load_dotenv
from nicegui import app, run, ui

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
BACKEND_URL = f"http://{os.getenv('HOST', 'localhost')}:{os.getenv('PORT', '8000')}"
UI_PORT = int(os.getenv("UI_PORT", "8080"))


class ChatInterface:
    """
    Main chat interface using NiceGUI.
    
    Provides streaming chat display, file upload, and session management.
    All operations are async to prevent UI blocking.
    """
    
    def __init__(self):
        self.session_id = "default"
        self.messages = []
        self.chat_container = None
        self.input_field = None
        self.status_label = None
        self.upload_dialog = None
        
    def setup_ui(self):
        """Set up the main UI components."""
        with ui.header(elevated=True).classes("items-center justify-between"):
            ui.label("RAG Document QA Chatbot").classes("text-h6")
            with ui.row():
                ui.button("Upload PDF", on_click=self.open_upload_dialog, icon="upload_file")
                ui.button("Clear Session", on_click=self.clear_session, icon="clear")
        
        # Status indicator
        self.status_label = ui.label("Ready").classes("text-green")
        
        # Chat container with scroll
        with ui.column().classes("w-full h-96 overflow-auto") as chat_container:
            self.chat_container = chat_container
        
        # Input area
        with ui.row().classes("w-full"):
            self.input_field = ui.input(
                placeholder="Ask a question about your documents...",
                on_change=self.on_input_change
            ).classes("flex-grow")
            ui.button("Send", on_click=self.send_message, icon="send")
        
        # Upload dialog (hidden initially)
        self.setup_upload_dialog()
    
    def setup_upload_dialog(self):
        """Set up the file upload dialog."""
        with ui.dialog() as upload_dialog:
            self.upload_dialog = upload_dialog
            with ui.card().classes("w-96"):
                ui.label("Upload PDF Document").classes("text-h6")
                
                # File upload component
                upload_area = ui.upload(
                    on_upload=self.handle_upload,
                    multiple=False,
                    accept=".pdf",
                    max_file_size=10_000_000,  # 10MB
                ).classes("w-full")
                
                with ui.row().classes("w-full justify-end"):
                    ui.button("Cancel", on_click=upload_dialog.close)
    
    def on_input_change(self, e):
        """Handle input field changes (Enter key support)."""
        if e.key == "Enter" and not e.shift:
            asyncio.create_task(self.send_message())
    
    async def send_message(self):
        """Send a message and stream the response."""
        message = self.input_field.value.strip()
        if not message:
            return
        
        # Clear input and add user message
        self.input_field.value = ""
        self.add_message("user", message)
        
        # Show thinking status
        self.status_label.text = "Thinking..."
        self.status_label.classes = "text-orange"
        
        try:
            # Create assistant message container for streaming
            assistant_container = self.add_message("assistant", "")
            
            # Stream the response
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream(
                    "POST",
                    f"{BACKEND_URL}/api/chat/stream",
                    json={"message": message, "session_id": self.session_id},
                    headers={"Content-Type": "application/json"}
                ) as response:
                    response.raise_for_status()
                    
                    accumulated_text = ""
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data = line[6:]  # Remove "data: " prefix
                            
                            if data == "[DONE]":
                                break
                            
                            try:
                                chunk = json.loads(data)
                                if chunk.get("content"):
                                    accumulated_text += chunk["content"]
                                    # Update the message container
                                    assistant_container.clear()
                                    with assistant_container:
                                        ui.markdown(accumulated_text)
                                
                            except json.JSONDecodeError:
                                continue
            
            # Update status
            self.status_label.text = "Ready"
            self.status_label.classes = "text-green"
            
        except Exception as e:
            logger.error("Failed to send message: %s", e)
            self.add_message("system", f"Error: {e}")
            self.status_label.text = "Error"
            self.status_label.classes = "text-red"
    
    def add_message(self, role: str, content: str):
        """Add a message to the chat display."""
        with self.chat_container:
            if role == "user":
                with ui.row().classes("w-full justify-end"):
                    ui.card().classes("bg-blue-100 max-w-md").with_elements([
                        ui.label(content)
                    ])
            elif role == "assistant":
                with ui.row().classes("w-full justify-start"):
                    message_container = ui.card().classes("bg-gray-100 max-w-md")
                    with message_container:
                        if content:
                            ui.markdown(content)
                    return message_container
            elif role == "system":
                with ui.row().classes("w-full justify-center"):
                    ui.label(content).classes("text-red italic")
        
        # Scroll to bottom
        self.scroll_to_bottom()
    
    def scroll_to_bottom(self):
        """Scroll chat to bottom."""
        # NiceGUI will auto-scroll in most cases
        pass
    
    def open_upload_dialog(self):
        """Open the file upload dialog."""
        self.upload_dialog.open()
    
    async def handle_upload(self, e):
        """Handle file upload."""
        if not e.files:
            return
        
        file_info = e.files[0]
        if not file_info.name.lower().endswith('.pdf'):
            ui.notify("Only PDF files are supported", type="negative")
            return
        
        self.status_label.text = "Uploading..."
        self.status_label.classes = "text-orange"
        
        try:
            # Prepare file for upload
            files = {
                "file": (file_info.name, file_info.content, "application/pdf")
            }
            data = {"session_id": self.session_id}
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{BACKEND_URL}/api/documents/upload",
                    files=files,
                    data=data
                )
                response.raise_for_status()
                
                result = response.json()
                if result.get("success"):
                    ui.notify(
                        f"Document uploaded: {result['message']}", 
                        type="positive"
                    )
                    self.add_message(
                        "system", 
                        f"📄 Uploaded: {file_info.name} "
                        f"({result['metadata']['page_count']} pages)"
                    )
                else:
                    ui.notify("Upload failed", type="negative")
        
        except Exception as e:
            logger.error("Upload failed: %s", e)
            ui.notify(f"Upload error: {e}", type="negative")
        
        finally:
            self.status_label.text = "Ready"
            self.status_label.classes = "text-green"
            self.upload_dialog.close()
    
    async def clear_session(self):
        """Clear the current session."""
        try:
            async with httpx.AsyncClient() as client:
                await client.delete(f"{BACKEND_URL}/api/sessions/{self.session_id}")
            
            # Clear chat display
            self.chat_container.clear()
            self.messages = []
            
            ui.notify("Session cleared", type="positive")
            
        except Exception as e:
            logger.error("Failed to clear session: %s", e)
            ui.notify(f"Clear session error: {e}", type="negative")


async def check_backend_health():
    """Check if the backend is running."""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{BACKEND_URL}/health", timeout=5.0)
            response.raise_for_status()
            logger.info("Backend health check passed")
            return True
    except Exception as e:
        logger.error("Backend health check failed: %s", e)
        return False


def create_app():
    """Create and configure the NiceGUI app."""
    
    @ui.page("/")
    async def main_page():
        """Main application page."""
        # Check backend connection
        if not await check_backend_health():
            ui.label("⚠️ Backend server not available").classes("text-red text-h6")
            ui.label(f"Please ensure the FastAPI server is running on {BACKEND_URL}")
            return
        
        # Set up the chat interface
        chat_interface = ChatInterface()
        chat_interface.setup_ui()
        
        # Welcome message
        chat_interface.add_message(
            "system", 
            "Welcome! Upload a PDF document and ask questions about it."
        )
    
    # Configure app
    app.on_startup(lambda: logger.info("NiceGUI app starting"))
    
    return app


if __name__ == "__main__":
    logger.info("Starting NiceGUI interface on port %d", UI_PORT)
    logger.info("Backend URL: %s", BACKEND_URL)
    
    create_app()
    
    run(
        host="localhost",
        port=UI_PORT,
        title="RAG Document QA Chatbot",
        dark=False,
        reload=False
    )