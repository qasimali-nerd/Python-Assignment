"""
Gemini LLM integration for Agno framework.
Provides a wrapper around Google's Gemini model for use with Agno agents.
"""

import os
import json
import logging
from typing import Optional, Dict, Any, AsyncGenerator
import asyncio

from agno.models.base import Model
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


class GeminiChat(Model):
    """
    Gemini LLM implementation for Agno framework.
    
    This class wraps Google's Gemini API to work with Agno's Model interface,
    providing both streaming and non-streaming text generation capabilities.
    """
    
    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        project_id: str = "aiml-365220",
        location: str = "us-central1",
        credentials_path: Optional[str] = None,
        **kwargs
    ):
        """Initialize Gemini LLM with Google Cloud credentials."""
        # Initialize the base Model class with required parameters
        super().__init__(
            id=model,  # Use model name as id
            name="GeminiChat",
            provider="Google",
            **kwargs
        )
        
        self.model = model
        self.project_id = project_id
        self.location = location
        
        # Set up credentials
        self._setup_credentials(credentials_path)
        
        # Initialize Gemini client
        try:
            self.client = genai.Client(
                vertexai=True,
                project=project_id,
                location=location,
            )
            logger.info(f"Initialized Gemini client with model: {model}")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise Exception(f"Gemini model did not load: {e}")
        
        # Default generation config
        self.generation_config = types.GenerateContentConfig(
            temperature=0.7,
            top_p=0.95,
            max_output_tokens=8192,
            response_modalities=["TEXT"],
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_HATE_SPEECH",
                    threshold="OFF"
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT", 
                    threshold="OFF"
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    threshold="OFF"
                ),
                types.SafetySetting(
                    category="HARM_CATEGORY_HARASSMENT",
                    threshold="OFF"
                )
            ]
        )
    
    def _setup_credentials(self, credentials_path: Optional[str] = None) -> None:
        """Set up Google Cloud credentials from file or environment."""
        import os.path as osp
        
        if credentials_path:
            # Make path absolute if it's relative
            abs_path = osp.abspath(credentials_path)
            if osp.exists(abs_path):
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = abs_path
                logger.info(f"Using credentials from: {abs_path}")
                return
            else:
                logger.warning(f"Credentials file not found: {abs_path}")
        
        # Try default location in project root
        default_path = "google-service-account.json"
        abs_default_path = osp.abspath(default_path)
        if osp.exists(abs_default_path):
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = abs_default_path
            logger.info(f"Using credentials from: {abs_default_path}")
            return
        
        # Try one level up (project root)
        parent_path = osp.join("..", "google-service-account.json")
        abs_parent_path = osp.abspath(parent_path)
        if osp.exists(abs_parent_path):
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = abs_parent_path
            logger.info(f"Using credentials from: {abs_parent_path}")
            return
        
        # Check if already set in environment
        existing_creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if existing_creds:
            logger.info(f"Using existing GOOGLE_APPLICATION_CREDENTIALS: {existing_creds}")
            return
        
        logger.error("No Google Cloud credentials found. Please ensure google-service-account.json exists in the project root.")
    
    def response(self, messages: list, **kwargs) -> str:
        """
        Generate a single response from messages.
        
        This method provides the main interface for Agno to get completions
        from the Gemini model.
        """
        try:
            # Convert Agno message format to Gemini format
            contents = self._convert_messages_to_contents(messages)
            
            # Merge any additional config
            config = self.generation_config
            if kwargs:
                # Update config with any provided parameters
                config_dict = {
                    "temperature": kwargs.get("temperature", config.temperature),
                    "top_p": kwargs.get("top_p", config.top_p),
                    "max_output_tokens": kwargs.get("max_tokens", config.max_output_tokens),
                    "response_modalities": config.response_modalities,
                    "safety_settings": config.safety_settings,
                }
                config = types.GenerateContentConfig(**config_dict)
            
            # Generate response
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            
            # Extract text from response
            if response.candidates and response.candidates[0].content.parts:
                text = response.candidates[0].content.parts[0].text
                logger.debug(f"Generated response: {len(text)} characters")
                return text
            else:
                logger.warning("Empty response from Gemini")
                return ""
                
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    async def aresponse(self, messages: list, **kwargs) -> str:
        """Async version of response method."""
        # Run the sync response method in a thread pool
        return await asyncio.to_thread(self.response, messages, **kwargs)
    
    async def astream_response(self, messages: list, **kwargs) -> AsyncGenerator[str, None]:
        """
        Stream response tokens as they are generated.
        
        Note: This is a simplified implementation. Full streaming would require
        the Gemini API to support server-sent events or chunked responses.
        """
        try:
            # For now, we'll simulate streaming by yielding the complete response
            # In chunks. A real implementation would use Gemini's streaming API
            full_response = await self.aresponse(messages, **kwargs)
            
            # Simulate streaming by yielding words
            words = full_response.split()
            for i, word in enumerate(words):
                if i == 0:
                    yield word
                else:
                    yield f" {word}"
                # Small delay to simulate real streaming
                await asyncio.sleep(0.01)
                
        except Exception as e:
            logger.error(f"Error in streaming response: {e}")
            yield f"Error: {str(e)}"
    
    def _convert_messages_to_contents(self, messages: list) -> list:
        """Convert Agno message format to Gemini Content format."""
        contents = []
        
        for message in messages:
            # Handle different message formats
            if isinstance(message, dict):
                role = message.get("role", "user")
                content = message.get("content", "")
            elif hasattr(message, 'role') and hasattr(message, 'content'):
                role = message.role
                content = message.content
            else:
                # Fallback: treat as string content
                role = "user"
                content = str(message)
            
            # Convert role to Gemini format
            if role == "assistant":
                gemini_role = "model"
            else:
                gemini_role = "user"
            
            # Create Gemini content
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[{"text": content}]
                )
            )
        
        return contents
    
    def invoke(self, messages: list, **kwargs) -> str:
        """
        Synchronous invocation - delegates to the existing response method.
        """
        return self.response(messages, **kwargs)
    
    async def ainvoke(self, messages: list, **kwargs) -> str:
        """
        Asynchronous invocation - delegates to aresponse.
        """
        return await self.aresponse(messages, **kwargs)
    
    def invoke_stream(self, messages: list, **kwargs):
        """
        Synchronous streaming - not implemented for now.
        """
        raise NotImplementedError("Synchronous streaming not implemented for GeminiChat")
    
    async def ainvoke_stream(self, messages: list, **kwargs):
        """
        Asynchronous streaming invocation.
        """
        async for chunk in self.astream_response(messages, **kwargs):
            yield chunk
    
    def _parse_provider_response(self, response):
        """
        Parse the provider response into Agno's expected format.
        This method is required by the Model abstract class.
        """
        # For our implementation, we handle response parsing in the response method
        # This method is used by Agno for more complex response parsing scenarios
        if hasattr(response, 'candidates') and response.candidates:
            if response.candidates[0].content.parts:
                return response.candidates[0].content.parts[0].text
        return ""
    
    def _parse_provider_response_delta(self, response_delta):
        """
        Parse streaming response deltas into Agno's expected format.
        This method is required by the Model abstract class.
        """
        # For our simplified streaming, we return the delta as-is
        return response_delta
    
    def generate_with_grounding(self, prompt: str) -> str:
        """Generate response with Google Search grounding."""
        try:
            contents = [types.Content(role="user", parts=[{"text": prompt}])]
            tools = [types.Tool(google_search=types.GoogleSearch())]
            
            config = types.GenerateContentConfig(
                temperature=0.3,
                top_p=0.95,
                max_output_tokens=8192,
                response_modalities=["TEXT"],
                safety_settings=self.generation_config.safety_settings,
                tools=tools,
            )
            
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            
            if response.candidates and response.candidates[0].content.parts:
                return response.candidates[0].content.parts[0].text
            else:
                return ""
                
        except Exception as e:
            logger.error(f"Error in grounded generation: {e}")
            raise
        """Generate response with Google Search grounding."""
        try:
            contents = [types.Content(role="user", parts=[{"text": prompt}])]
            tools = [types.Tool(google_search=types.GoogleSearch())]
            
            config = types.GenerateContentConfig(
                temperature=0.3,
                top_p=0.95,
                max_output_tokens=8192,
                response_modalities=["TEXT"],
                safety_settings=self.generation_config.safety_settings,
                tools=tools,
            )
            
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            
            if response.candidates and response.candidates[0].content.parts:
                return response.candidates[0].content.parts[0].text
            else:
                return ""
                
        except Exception as e:
            logger.error(f"Error in grounded generation: {e}")
            raise