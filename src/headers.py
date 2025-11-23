from .utils import AbstractLogged
from dataclasses import dataclass, field, fields
from abc import ABC, abstractmethod
from typing import Iterator, TypeVar, Generic, Hashable, Any, Optional, List, Union, Dict
import time

JSONSerializable = Union[
    str, int, float, bool, None, dict[str, "JSONSerializable"], list["JSONSerializable"]
]

@dataclass
class ChatMessage:
    '''
    Chat message
    '''
    role: str
    content: str


@dataclass
class Problem():
    '''
    Coding problem
    '''
    task_id: str # Task ID
    
    def __eq__(self, other):
        if not isinstance(other, Problem):
            return NotImplemented
        return self.task_id == other.task_id

    @staticmethod
    def filter_out_unrelated_kwargs(clss, kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        Filters out keys from the kwargs dictionary that are not fields of the given class.
        
        Args:
            cls (Type): The class to filter kwargs for.
            kwargs (Dict[str, Any]): The dictionary of keyword arguments.
            
        Returns:
            Dict[str, Any]: Filtered keyword arguments.
        """
        valid_keys = {field.name for field in fields(clss)}
        # print("valid keys", valid_keys)
        return {key: value for key, value in kwargs.items() if key in valid_keys}
    
    def __init__(self, task_id, **kwargs):
        self.task_id = task_id
        # Filter kwargs based on the class fields and then set attributes
        filtered_kwargs = Problem.filter_out_unrelated_kwargs(self.__class__, kwargs)
        for key, value in filtered_kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> dict[str, Any]:
        '''
        Returns a dictionary representation of the problem
        '''
        return {"task_id": self.task_id}
    
    @abstractmethod
    def evaluate(self, solution: str) -> float:
        '''
        Returns the reward for a given solution to a problem
        '''
        pass

    @abstractmethod
    def gen_prompt(self) -> str:
        '''
        Prompts the LLM to generate a solution to the problem
        '''
        pass

    @abstractmethod
    def gen_chat_prompt(self) -> list[ChatMessage]:
        '''
        Prompts the LLM to generate a solution to the problem in chat format
        '''
        pass

    @abstractmethod
    def parse_output(self, output: str) -> str:
        '''
        Parses the output from the LLM response
        '''
        pass

    def gen_aux_chat_prompt(self) -> list[ChatMessage]:
        '''
        Generates an auxiliary prompt for the LLM
        '''
        raise NotImplementedError
    
    def parse_aux_output(self, output: str) -> dict:
        '''
        Parses the output from the LLM response
        '''
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def load_problems(**kwargs) -> list['Problem'] | Iterator['Problem']:
        '''
        Load problems
        '''
        pass
    
    def get_stop_strs(self) -> list[str]:
        '''
        Returns the stop strings for the problem
        '''
        return []
    

@dataclass
class SolverReturn():
    '''
    Return type for solvers
    '''
    best_answer: str = ''
    generated_answers: list[str] = field(default_factory=list)
    extra_kwargs: dict[str, JSONSerializable] = field(default_factory=dict)
    output_tokens: int = 0
    total_tokens: int = 0
    total_requests: int = 0
    total_runtime: float = 0.0
    resident_memory_usage: float = 0.0
    peak_memory_usage: float = 0.0
    model_runtime: float = 0.0


@dataclass
class DecompDataPoint:
    completion: str
    reward: float
    partial_solution_steps: list[str]
    corresponding_step: str # usually the best step

@dataclass
class DecompSolverReturn(SolverReturn):
    '''
    Adds additional data points for solvers that decompose the solution
    '''
    data_points: list[dict] = field(default_factory=list) # dictionary format: {"completion": str, "reward": float, "partial_solution_steps": list[str], "corresponding_step": str}
    final_partition: list[str] = field(default_factory=list)
    total_partition_steps: int = 0

class Solver(AbstractLogged):
    '''
    Abstract class for generating solutions to problems
    '''

    @abstractmethod
    def solve(self, problem: Problem) -> SolverReturn:
        '''
        Generate a solution to a problem. Solution will be encoded in the `solution` attribute of the problem.
        '''
        pass

class Trainer(AbstractLogged):
    '''
    Abstract class for training models
    '''

    @abstractmethod
    def train(self, problems: list[Problem]) -> None:
        '''
        Train the model on a list of problems
        '''
        pass

@dataclass
class LLMResponse:
    content: str
    logprob: float
    input_tokens: int
    output_tokens: int
    
    def get_total_tokens(self):
        return self.input_tokens + self.output_tokens

class CompletionModel(AbstractLogged, ABC):
    def __init__(self, name: str):
        self.name = name
        self.total_requests = 0
        self.total_tokens = 0
        self.output_tokens = 0
        self.total_runtime = 0.0  # New: track total time spent generating completions
        self.default_temperature = 0.0
        super().__init__()

    def set_temperature(self, temperature: float):
        self.default_temperature = temperature

    def reset_stats(self):
        self.total_requests = 0
        self.total_tokens = 0
        self.output_tokens = 0
        self.total_runtime = 0.0  # Reset runtime too

    def add_request(self, input_tokens: int, output_tokens: int):
        self.total_requests += 1
        self.total_tokens += input_tokens + output_tokens
        self.output_tokens += output_tokens

    def __repr__(self) -> str:
        return f'{self.name}'

    def complete(
        self,
        input: str,
        temperature: float = 0.8,
        num_comps: int = 1,
        max_tokens: Optional[int] = None,
        stop_strs: Optional[List[str]] = None
    ) -> List['LLMResponse']:
        self.logger.info(f"Completing with input:\n{input}")
        
        start_time = time.perf_counter()  # Start timing
        out = self._generate_request(
            input,
            max_tokens=max_tokens,
            temperature=temperature,
            num_comps=num_comps,
            stop_strs=stop_strs
        )
        end_time = time.perf_counter()  # End timing
        
        elapsed = end_time - start_time
        self.total_runtime += elapsed  # Update cumulative runtime

        self.logger.info(f"Completion took {elapsed:.3f} seconds")
        self.logger.info(f"First generated output:\n{out[0].content}")
        
        return out

    @abstractmethod
    def _generate_request(
        self,
        input_data: str,
        temperature: float,
        num_comps: int,
        max_tokens: Optional[int] = None,
        stop_strs: Optional[List[str]] = None
    ) -> List['LLMResponse']:
        pass

class ChatModel(AbstractLogged, ABC):
    """
    Abstract base class for chat-based models. This class parallels the
    CompletionModel but handles a list of ChatMessages as input.
    """

    def __init__(self, name: str):
        self.name = name
        self.total_requests = 0
        self.total_tokens = 0
        self.output_tokens = 0
        self.default_temperature = 0.0
        super().__init__()

    def set_temperature(self, temperature: float):
        """
        Sets a default temperature to be used in chats (if not otherwise specified).
        """
        self.default_temperature = temperature

    def reset_stats(self):
        """
        Resets the usage statistics (requests, tokens, etc.).
        """
        self.total_requests = 0
        self.total_tokens = 0
        self.output_tokens = 0

    def add_request(self, input_tokens: int, output_tokens: int):
        """
        Adds to the usage statistics.
        """
        self.total_requests += 1
        self.total_tokens += input_tokens + output_tokens
        self.output_tokens += output_tokens

    def __repr__(self) -> str:
        return f"{self.name}"

    def chat(
        self,
        messages: List[ChatMessage],
        temperature: float = 0.8,
        num_comps: int = 1,
        max_tokens: Optional[int] = None,
        stop_strs: Optional[List[str]] = None
    ) -> List[LLMResponse]:
        """
        Generate one or more responses from a list of ChatMessages.

        :param messages: A list of ChatMessage objects containing role and content.
        :param max_tokens: Maximum tokens allowed in the response. If None, then unconstrained.
        :param temperature: Temperature setting for sampling-based models.
        :param num_comps: Number of parallel completions/responses.
        :param stop_strs: List of strings at which generation should stop.
        :return: A list of LLMResponse objects.
        """
        # Log the messages for debugging
        self.logger.info(f"ChatModel '{self.name}' called with messages:")
        for idx, msg in enumerate(messages):
            self.logger.info(f" - Message {idx} [{msg.role}]: {msg.content}")

        # Generate the chat responses
        out = self._generate_chat_request(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            num_comps=num_comps,
            stop_strs=stop_strs
        )

        # Log and/or print the generated content for debugging
        self.logger.info(f"First generated output:\n{out[0].content}")
        return out

    @abstractmethod
    def _generate_chat_request(
        self,
        messages: List[ChatMessage],
        temperature: float,
        num_comps: int,
        max_tokens: Optional[int] = None,
        stop_strs: Optional[List[str]] = None
    ) -> List[LLMResponse]:
        """
        Subclasses must implement the logic for sending messages to the
        underlying chat model and returning a list of LLMResponse objects.
        """
        pass

class ChatModelAsCompletionModel(CompletionModel):
    """
    Wraps any ChatModel to provide a CompletionModel-like interface.
    
    When you call .complete(), it converts the input string into a 
    single user message and forwards it to the wrapped ChatModel.
    """

    def __init__(
        self,
        chat_model: ChatModel,
        system_preamble: str = "You are a helpful assistant."
    ):
        """
        :param chat_model: An instance of ChatModel to wrap.
        :param system_preamble: A system message to guide the assistant's behavior.
                                Defaults to a generic helpful assistant message.
        """
        super().__init__(chat_model.name)
        self.chat_model = chat_model
        self.system_preamble = system_preamble

    def _generate_request(
        self,
        input_data: str,
        temperature: float,
        num_comps: int,
        max_tokens: Optional[int] = None,
        stop_strs: Optional[List[str]] = None
    ) -> List[LLMResponse]:
        """
        Converts the input string to a single `user`-role ChatMessage,
        then delegates to the underlying ChatModel. Returns a list of LLMResponse.
        """

        # Prepare a single user message
        messages = [
            ChatMessage(role="system", content=self.system_preamble),
            ChatMessage(role="user", content=input_data)
        ]

        # Call the underlying ChatModel
        chat_responses = self.chat_model.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            num_comps=num_comps,
            stop_strs=stop_strs
        )

        # Convert ChatModel responses to CompletionModel-like LLMResponses
        out = []
        for resp in chat_responses:
            # ChatModel already returns LLMResponse objects, 
            # so you can just reuse them (or transform if needed).
            # We'll track stats the same way the completion model does:
            self.add_request(resp.input_tokens, resp.output_tokens)
            out.append(resp)

        return out
    