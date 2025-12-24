"""Main TUI application for Memory Hole."""

import asyncio
import os
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, Input

from ..context import ContextConfig, ContextManager
from ..database.connection import Database
from ..database.models import ChatMessage
from ..database.queries import DatabaseQueries
from ..embedder.ollama import OllamaEmbedder
from ..llm.base import BaseLLM
from ..llm.ollama import OllamaLLM
from ..llm.openai_llm import OpenAILLM
from ..rag.ingestion import MarkdownIngestion
from .widgets import MessageList, PasteDocumentModal, SidePanel, StreamingModal, TokenUsageWidget


load_dotenv()


class ChatInput(Input):
    """Custom input widget for chat messages."""

    DEFAULT_CSS = """
    ChatInput {
        dock: bottom;
        margin: 1;
    }
    """


class MemoryHoleApp(App):
    """Memory Hole TUI chat application."""

    TITLE = "Memory Hole"
    SUB_TITLE = "RAG-powered AI Chat"

    CSS = """
    Screen {
        background: $surface;
    }

    #main-container {
        height: 100%;
    }

    #chat-container {
        width: 1fr;
    }
    """

    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("ctrl+q", "quit", "Quit"),
        ("escape", "cancel_generation", "Cancel"),
        ("ctrl+t", "toggle_side_panel", "Toggle Panel"),
        ("ctrl+n", "paste_document", "Paste Document"),
    ]

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the app."""
        super().__init__(*args, **kwargs)
        self.db: Database | None = None
        self.queries: DatabaseQueries | None = None
        self.llm: BaseLLM | None = None
        self.embedder: OllamaEmbedder | None = None
        self.context_manager: ContextManager | None = None
        self.generation_task: Optional[asyncio.Task] = None
        self.system_prompt: str | None = None

    def compose(self) -> ComposeResult:
        """Compose the application layout."""
        yield Header()
        with Horizontal(id="main-container"):
            with Vertical(id="chat-container"):
                yield MessageList(id="messages")
                yield ChatInput(
                    placeholder="Type a message... (press Enter to send)",
                    id="chat-input",
                )
            yield SidePanel(id="side-panel")
        yield Footer()

    def on_mount(self) -> None:
        """Called when app starts."""
        # Focus the input field
        self.query_one("#chat-input", ChatInput).focus()

        # Test: Verify widget can display text
        message_list = self.query_one("#messages", MessageList)
        self.log(f"MessageList widget found: {message_list}")
        
        # Load messages from database
        self.call_later(self._load_messages)

    async def _load_messages(self) -> None:
        """Load recent messages from database."""
        # Load system prompt first - app cannot run without it
        system_prompt_path = os.getenv("SYSTEM_PROMPT", "system_prompt.txt")
        try:
            with open(system_prompt_path, "r") as f:
                self.system_prompt = f.read().strip()
        except FileNotFoundError:
            message_list = self.query_one("#messages", MessageList)
            error_msg = ChatMessage(
                id=0,
                role="system",
                content=f"FATAL ERROR: System prompt file not found: {system_prompt_path}\n"
                        f"Set SYSTEM_PROMPT environment variable to a valid file path or "
                        f"create {system_prompt_path}",
                user_prompt="",
                created_at=None,
            )
            message_list.add_message(error_msg)
            return
        
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            # No database configured, show welcome message
            return

        try:
            # Connect to database
            self.db = Database(database_url)
            await self.db.connect()
            self.queries = DatabaseQueries(self.db.get_pool())

            # Initialize LLM based on provider
            llm_provider = os.getenv("LLM_PROVIDER", "ollama").lower()
            ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            
            if llm_provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not set")
                
                model = os.getenv("OPENAI_MODEL", "gpt-4")
                base_url = os.getenv("OPENAI_BASE_URL") or None
                timeout = float(os.getenv("OPENAI_TIMEOUT", "120.0"))
                
                self.llm = OpenAILLM(
                    api_key=api_key,
                    model=model,
                    base_url=base_url,
                    timeout=timeout,
                )
                self.log(f"Using OpenAI LLM: {model}")
            else:
                # Default to Ollama
                ollama_model = os.getenv("OLLAMA_MODEL", "llama2")
                
                self.llm = OllamaLLM(
                    base_url=ollama_host,
                    model=ollama_model,
                    timeout="120.0",
                )
                self.log(f"Using Ollama LLM: {ollama_model}")

            # Initialize embedder
            embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
            self.embedder = OllamaEmbedder(base_url=ollama_host, model=embedding_model)

            # Initialize context manager with config from environment
            context_config = ContextConfig.from_env()
            self.context_manager = ContextManager(
                db=self.db, 
                embedder=self.embedder,
                config=context_config
            )

            # Load recent messages
            max_messages = int(os.getenv("MAX_CONTEXT_MESSAGES", "50"))
            messages = await self.queries.get_recent_messages(limit=max_messages)

            # Display messages
            message_list = self.query_one("#messages", MessageList)
            self.log(f"Loaded {len(messages)} messages from database")
            message_list.set_messages(messages)

        except Exception as e:
            # Show error in message area
            message_list = self.query_one("#messages", MessageList)
            error_msg = ChatMessage(
                id=0,
                role="system",
                user_prompt="",
                content=f"Error loading messages: {e}",
                created_at=None,
            )
            message_list.add_message(error_msg)

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle message submission."""
        message = event.value.strip()

        if not message:
            return

        # Clear input
        event.input.value = ""

        try:
            # chat_msg = await self.queries.insert_chat_message(
            #     role="user",
            #     content=message,
            # )

            # Assemble context using context manager (same as TUI)
            message = ChatMessage(
                id=0,
                role="user",
                content=message,
                user_prompt=message,
                created_at=None,
            )

            # Display user message
            message_list = self.query_one("#messages", MessageList)
            self.log(f"Adding user message: {message.content[:50]}...")
            message_list.add_message(message)

            # Generate LLM response (streaming)
            self.generation_task = asyncio.create_task(self._generate_response_streaming(message))

        except Exception as e:
            # Show error
            error_msg = ChatMessage(
                id=0,
                role="system",
                user_prompt="",
                content=f"Error saving message: {e}",
                created_at=None,
            )
            message_list = self.query_one("#messages", MessageList)
            message_list.add_message(error_msg)

    async def _generate_response_streaming(self, message: ChatMessage) -> None:
        """Generate LLM response with streaming for the conversation."""
        message_list = self.query_one("#messages", MessageList)

        try:
            # Assemble context using context manager
            context = await self.context_manager.assemble_context(
                user_query=message.content,
                system_prompt=self.system_prompt,
            )

            user_message = await self.queries.insert_chat_message(
                role="user",
                content=context.messages[-1].content,
                user_prompt=message.content,
            )
            
            # Log context stats for debugging
            self.log(
                f"Context assembled: {context.total_tokens} tokens "
                f"({context.num_recent_messages} messages, "
                f"{context.num_summaries} summaries, "
                f"{context.num_rag_chunks} RAG chunks)"
            )

            # Update token usage widget
            token_widget = self.query_one("#token-usage", TokenUsageWidget)
            token_widget.update_context(context)

            # Show streaming modal
            # message_list.start_streaming_response()
            # await self.push_screen(StreamingModal())

            # Stream response chunks using assembled context
            chunks = []
            async for chunk in self.llm.generate_stream(context.messages):
                chunks.append(chunk)

            # Close modal
            # self.pop_screen()

            # Get complete response
            # complete_response = message_list.finish_streaming_response()
            complete_response = "".join(chunks)

            if not complete_response.strip():
                # Empty response, show error
                error_msg = ChatMessage(
                    id=0,
                    role="system",
                    user_prompt="",
                    content="Received empty response from LLM.",
                    created_at=None,
                )
                message_list.add_message(error_msg)
                return

            # Save assistant response
            assistant_msg = await self.queries.insert_chat_message(
                role="assistant",
                content=complete_response,
                model=self.llm.model,
            )

            # Add the saved message to display
            self.log(f"Adding assistant message: {assistant_msg.content[:50]}...")
            message_list.add_message(assistant_msg)

        except asyncio.CancelledError:
            # Close modal if open
            # self.pop_screen()
            
            # Generation was cancelled
            message_list.cancel_streaming_response()
            error_msg = ChatMessage(
                id=0,
                role="system",
                user_prompt="",
                content="Response generation cancelled.",
                created_at=None,
            )
            message_list.add_message(error_msg)
            raise

        except Exception as e:
            # Close modal if open
            self.pop_screen()
            # Show error
            message_list.cancel_streaming_response()
            error_msg = ChatMessage(
                id=0,
                role="system",
                user_prompt="",
                content=f"Error generating response: {e}",
                created_at=None,
            )
            message_list.add_message(error_msg)

    def action_cancel_generation(self) -> None:
        """Cancel ongoing LLM generation."""
        if self.generation_task and not self.generation_task.done():
            self.generation_task.cancel()
            self.generation_task = None

    def action_toggle_side_panel(self) -> None:
        """Toggle the visibility of the side panel."""
        side_panel = self.query_one("#side-panel", SidePanel)
        side_panel.display = not side_panel.display

    def action_paste_document(self) -> None:
        """Open modal to paste a document."""
        self.push_screen(PasteDocumentModal(), self._handle_pasted_document)

    async def _handle_pasted_document(self, result: tuple[str, str] | None) -> None:
        """
        Handle the result of the paste document modal.
        
        Args:
            result: Tuple of (title, content) or None if cancelled
        """
        if result is None:
            return
        
        title, content = result
        
        if not content:
            return
        
        # Generate a unique identifier for this pasted document
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        doc_title = title if title else f"pasted_document_{timestamp}"
        source_path = f"paste://{doc_title}"
        
        message_list = self.query_one("#messages", MessageList)
        
        try:
            # Show status message
            status_msg = ChatMessage(
                id=0,
                role="system",
                user_prompt="",
                content=f"Ingesting pasted document: {doc_title}...",
                created_at=None,
            )
            message_list.add_message(status_msg)
            
            # Initialize ingestion system if not already done
            if not self.db or not self.embedder:
                raise RuntimeError("Database or embedder not initialized")
            
            chunk_size = int(os.getenv("CHUNK_SIZE", "512"))
            chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "64"))
            
            ingestion = MarkdownIngestion(
                db=self.db,
                embedder=self.embedder,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            
            # Ingest the document (treating it as plain text/markdown)
            # Store metadata about when it was pasted
            metadata = {
                "pasted_at": timestamp,
                "title": doc_title,
                "source": "manual_paste",
            }
            
            chunk_count = await ingestion.ingest_markdown(
                source_type="paste",
                source_path=source_path,
                markdown_content=content,
                original_content=content,
                metadata=metadata,
            )
            
            # Show success message
            success_msg = ChatMessage(
                id=0,
                role="system",
                user_prompt="",
                content=f"✓ Successfully ingested '{doc_title}' ({chunk_count} chunks)",
                created_at=None,
            )
            message_list.add_message(success_msg)
            
            self.log(f"Ingested pasted document: {doc_title} ({chunk_count} chunks)")
            
        except Exception as e:
            # Show error message
            error_msg = ChatMessage(
                id=0,
                role="system",
                user_prompt="",
                content=f"✗ Error ingesting document: {e}",
                created_at=None,
            )
            message_list.add_message(error_msg)
            self.log(f"Error ingesting pasted document: {e}")

    async def on_unmount(self) -> None:
        """Clean up when app closes."""
        # Cancel any ongoing generation
        if self.generation_task and not self.generation_task.done():
            self.generation_task.cancel()
            try:
                await self.generation_task
            except asyncio.CancelledError:
                pass

        if self.llm:
            await self.llm.close()
        if self.embedder:
            await self.embedder.close()
        if self.db:
            await self.db.close()


def run() -> None:
    """Run the Memory Hole TUI application."""
    app = MemoryHoleApp()
    app.run()
