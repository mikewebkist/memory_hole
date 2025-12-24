"""Custom widgets for Memory Hole TUI."""

from typing import Optional

from rich.markdown import Markdown
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, RichLog, Static, TextArea

from ..context import AssembledContext
from ..database.models import ChatMessage


class StreamingModal(ModalScreen):
    """Modal screen that shows streaming status."""

    DEFAULT_CSS = """
    StreamingModal {
        align: center middle;
    }

    StreamingModal > Vertical {
        background: $panel;
        border: thick $primary;
        width: 50;
        height: auto;
        padding: 2;
    }

    StreamingModal Label {
        width: 100%;
        text-align: center;
    }
    """

    def compose(self) -> ComposeResult:
        """Compose the modal layout."""
        with Vertical():
            yield Label("[bold green]Assistant is thinking...[/bold green]", id="streaming-label")
            yield Label("[italic dim]Press ESC to cancel[/italic dim]")


class MessageList(RichLog):
    """Widget to display a list of chat messages with role-based formatting."""

    DEFAULT_CSS = """
    MessageList {
        height: 1fr;
        border: solid $primary;
        padding: 1;
        overflow-y: auto;
        scrollbar-gutter: stable;
    }
    
    .user-message {
        color: $accent;
    }
    
    .assistant-message {
        color: $success;
    }
    
    .system-message {
        color: $warning;
        text-style: italic;
    }
    """

    def __init__(self, *args, **kwargs) -> None:
        """Initialize message list."""
        super().__init__(*args, **kwargs, wrap=True, auto_scroll=True, markup=True)
        self.messages: list[ChatMessage] = []
        self.streaming_content: Optional[str] = None
        self.streaming_active: bool = False

    def set_messages(self, messages: list[ChatMessage]) -> None:
        """
        Set the messages to display.

        Args:
            messages: List of ChatMessage objects from database
        """
        self.messages = messages
        self.streaming_content = None
        self.streaming_active = False
        self._render_messages()

    def add_message(self, message: ChatMessage) -> None:
        """
        Add a new message to the display.

        Args:
            message: ChatMessage object to add
        """
        self.messages.append(message)
        self.streaming_content = None
        self.streaming_active = False
        self._write_message(message)

    def start_streaming_response(self) -> None:
        """Start a streaming assistant response."""
        self.streaming_content = ""
        self.streaming_active = True
        # Modal will be shown by the app, not by this widget

    def update_streaming_response(self, chunk: str) -> None:
        """
        Update the streaming response with a new chunk.

        Args:
            chunk: Text chunk to append
        """
        if self.streaming_content is not None:
            self.streaming_content += chunk
            # Don't write each chunk - accumulate in memory only

    def finish_streaming_response(self) -> str:
        """
        Finish the streaming response and return the complete content.
        
        Note: This only returns the content without displaying it.
        The caller should add the message via add_message() after saving to DB.

        Returns:
            Complete streamed content
        """
        content = self.streaming_content or ""
        self.streaming_content = None
        self.streaming_active = False
        
        # Don't write here - let the caller add_message() after DB save
        # This prevents duplicate display
        
        return content

    def cancel_streaming_response(self) -> None:
        """Cancel the streaming response."""
        self.streaming_content = None
        self.streaming_active = False
        self.write("[italic red](cancelled)[/italic red]")
        self.write("")  # Blank line

    def _render_messages(self) -> None:
        """Render all messages with role-based formatting."""
        self.clear()
        
        if not self.messages and not self.streaming_active:
            self.write("[italic]Welcome to Memory Hole!\n\nType a message below to start chatting.[/italic]")
            return

        for msg in self.messages:
            self._write_message(msg)
    
    def _write_message(self, msg: ChatMessage) -> None:
        """Write a single message to the log.
        
        Args:
            msg: Message to write
        """
        # Format role label
        if msg.role == "user":
            role_label = "[bold cyan]You:[/bold cyan]"
        elif msg.role == "assistant":
            role_label = "[bold green]Assistant:[/bold green]"
        elif msg.role == "system":
            role_label = "[italic yellow]System:[/italic yellow]"
        else:
            role_label = f"[bold]{msg.role.capitalize()}:[/bold]"

        # Write role label
        self.write(role_label)
        
        # Write message content as Markdown
        markdown = Markdown(msg.content.strip())
        self.write(markdown)
        self.write("")  # Blank line between messages


class TokenUsageWidget(Static):
    """Widget to display token usage statistics for the most recent context."""

    DEFAULT_CSS = """
    TokenUsageWidget {
        height: auto;
        border: solid $primary;
        padding: 1;
        margin-bottom: 1;
    }
    
    TokenUsageWidget .title {
        text-style: bold;
        color: $accent;
    }
    
    TokenUsageWidget .stat-line {
        padding-left: 2;
    }
    
    TokenUsageWidget .total {
        text-style: bold;
        color: $success;
    }
    """

    def __init__(self, *args, **kwargs) -> None:
        """Initialize token usage widget."""
        super().__init__(*args, **kwargs)
        self.context: Optional[AssembledContext] = None

    def update_context(self, context: AssembledContext) -> None:
        """
        Update the widget with new context statistics.

        Args:
            context: AssembledContext object with token stats
        """
        self.context = context
        self._render_stats()

    def _render_stats(self) -> None:
        """Render the token usage statistics."""
        if not self.context:
            self.update("[dim italic]No context data available[/dim italic]")
            return

        ctx = self.context
        
        # Calculate percentages
        total = ctx.total_tokens
        recent_pct = (ctx.recent_message_tokens / total * 100) if total > 0 else 0
        summary_pct = (ctx.summary_tokens / total * 100) if total > 0 else 0
        rag_pct = (ctx.rag_tokens / total * 100) if total > 0 else 0
        
        # Build the display
        lines = [
            "[bold cyan]📊 Token Usage[/bold cyan]",
            "",
            f"[bold]Total:[/bold] [green]{total}[/green] tokens",
            "",
            "[bold]Breakdown:[/bold]",
            f"  💬 Recent msgs: [cyan]{ctx.num_recent_messages}[/cyan] msgs, {ctx.recent_message_tokens} tokens ({recent_pct:.0f}%)",
            f"  📝 Summaries: [yellow]{ctx.num_summaries}[/yellow] items, {ctx.summary_tokens} tokens ({summary_pct:.0f}%)",
            f"  📚 RAG docs: [magenta]{ctx.num_rag_chunks}[/magenta] chunks, {ctx.rag_tokens} tokens ({rag_pct:.0f}%)",
            "",
            f"[dim]Messages in context: {len(ctx.messages)}[/dim]",
        ]
        
        self.update("\n".join(lines))


class SidePanel(VerticalScroll):
    """Right-hand side panel containing various info widgets."""

    DEFAULT_CSS = """
    SidePanel {
        width: 40;
        background: $panel;
        border-left: solid $primary;
        padding: 1;
    }
    """

    def compose(self) -> ComposeResult:
        """Compose the side panel layout."""
        yield TokenUsageWidget(id="token-usage")
        # Future widgets can be added here


class PasteDocumentModal(ModalScreen):
    """Modal screen for pasting document content directly."""

    DEFAULT_CSS = """
    PasteDocumentModal {
        align: center middle;
    }

    PasteDocumentModal > Vertical {
        background: $panel;
        border: thick $primary;
        width: 80;
        height: 80%;
        padding: 2;
    }

    PasteDocumentModal Label {
        width: 100%;
        margin-bottom: 1;
    }

    PasteDocumentModal Input {
        width: 100%;
        margin-bottom: 1;
    }

    PasteDocumentModal TextArea {
        height: 1fr;
        border: solid $accent;
        margin-bottom: 1;
    }

    PasteDocumentModal Horizontal {
        width: 100%;
        height: auto;
        align: center middle;
    }

    PasteDocumentModal Button {
        margin: 0 1;
    }
    """

    def compose(self) -> ComposeResult:
        """Compose the modal layout."""
        with Vertical():
            yield Label("[bold cyan]📄 Paste Document[/bold cyan]")
            yield Label("[dim]Enter a title and paste your document content below:[/dim]")
            yield Input(
                placeholder="Document title (optional)",
                id="doc-title"
            )
            yield TextArea(id="doc-content")
            with Horizontal():
                yield Button("Submit", variant="primary", id="submit-btn")
                yield Button("Cancel", variant="default", id="cancel-btn")

    def on_mount(self) -> None:
        """Focus the title input when modal opens."""
        self.query_one("#doc-title", Input).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle button presses."""
        if event.button.id == "submit-btn":
            title_input = self.query_one("#doc-title", Input)
            content_area = self.query_one("#doc-content", TextArea)
            
            title = title_input.value.strip()
            content = content_area.text.strip()
            
            if not content:
                # Don't submit empty content
                return
            
            # Return the data to the caller
            self.dismiss((title, content))
        else:
            # Cancel
            self.dismiss(None)
