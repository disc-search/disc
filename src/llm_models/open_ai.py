from optparse import Option
import openai
from typing import List, Optional
from dataclasses import dataclass

# Adjust these imports to match your project's file organization
from ..utils import AbstractLogged  
from ..headers import ChatModel, LLMResponse, ChatMessage


class GPTChatModel(ChatModel):
    """
    A chat-based model that uses the Chat Completions endpoint
    under the hood (e.g., gpt-3.5-turbo, gpt-4, etc.).
    
    This class automatically inserts a system message preamble at the start
    of the conversation.
    """

    def __init__(self, model_name: str, system_preamble: str = "You are a helpful assistant."):
        """
        :param model_name: The name of a chat-capable model (e.g., "gpt-3.5-turbo").
        :param system_preamble: A system message to guide the assistant's behavior.
                                Defaults to a generic helpful assistant message.
        """
        super().__init__(model_name)
        self.client = openai.OpenAI()  # Client-based usage
        self.system_preamble = system_preamble

    def _generate_chat_request(
        self,
        messages: List[ChatMessage],
        temperature: float,
        num_comps: int,
        max_tokens: Optional[int] = None,
        stop_strs: Optional[List[str]] = None
    ) -> List[LLMResponse]:
        """
        Internal method that calls the Chat Completions endpoint using a list of ChatMessage objects.
        It prepends the system preamble automatically.
        """
        # Build the conversation payload for OpenAI
        # Insert the system message at the beginning
        openai_messages = [
            {"role": "system", "content": self.system_preamble}
        ]
        for msg in messages:
            openai_messages.append({"role": msg.role, "content": msg.content})

        # Make the API call to chat.completions
        response = self.client.chat.completions.create(
            model=self.name,
            messages=openai_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            stop=stop_strs,
            n=num_comps,
        )

        # Use the 'usage' field to track tokens
        usage = response.usage
        # If usage isn’t returned or has no data (edge cases), default to 0
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0

        # Build a list of LLMResponse objects
        out = []
        # Chat completions typically have "choices"; each choice has a 'message'
        for choice in response.choices:
            content = choice.message.content

            # The Chat endpoint does not provide token-level logprobs, so we set 0.0
            llm_response = LLMResponse(
                content=content,
                logprob=0.0,
                input_tokens=input_tokens,
                output_tokens=output_tokens
            )
            out.append(llm_response)

            # Update usage statistics for each choice
            self.add_request(input_tokens, output_tokens)

        return out


# ------------------------------------------------------------------------
# Subclasses for Specific Chat Models
# ------------------------------------------------------------------------

class GPT4o(GPTChatModel):
    """A subclass specialized for 'gpt-4o' (fictional) chat model."""
    def __init__(self):
        super().__init__("gpt-4o")


class GPT4oMini(GPTChatModel):
    """A subclass specialized for 'gpt-4o-mini' (fictional) chat model."""
    def __init__(self):
        super().__init__("gpt-4o-mini")


class GPT35(GPTChatModel):
    """A subclass specialized for the 'gpt-3.5-turbo' chat model."""
    def __init__(self):
        super().__init__("gpt-3.5-turbo")
