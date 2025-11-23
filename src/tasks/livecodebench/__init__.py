'''
Adapted from https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/benchmarks/code_generation.py#L43 

Prompting adapted from https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/prompts/code_generation.py 
'''

import io
import json
import zlib
import pickle
import base64
import random
from dataclasses import field, dataclass
from typing import Any, Optional, List, Iterator
import logging
from enum import Enum


from ...headers import Problem, ChatMessage

from datasets import load_dataset
# from .reindent import run as run_reindent
from transformers import AutoTokenizer, AutoModelWithLMHead, AutoModelForCausalLM

# for timing and debugging
from datetime import datetime, date
from tqdm import tqdm
from .compute_code_generation_metrics import check_correctness

class PromptConstants:
    SYSTEM_MESSAGE_GENERIC = f"You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests."

    SYSTEM_MESSAGE_GEMINI = f"You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests. Do NOT use system calls like `exit` in the generated program. Ensure that the first code block contains the solution."

    SYSTEM_MESSAGE_GEMINITHINK = f"You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests."

    SYSTEM_MESSAGE_DEEPSEEK = f"You are an AI programming assistant, utilizing the DeepSeek Coder model, developed by DeepSeek Company, and you answer questions related to computer science."

    SYSTEM_MESSAGE_CODEQWEN = (
        f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user"
    )

    FORMATTING_MESSAGE_WITH_STARTER_CODE = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."

    FORMATTING_WITHOUT_STARTER_CODE = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."


class Platform(Enum):
    LEETCODE = "leetcode"
    CODEFORCES = "codeforces"
    ATCODER = "atcoder"


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class TestType(Enum):
    STDIN = "stdin"
    FUNCTIONAL = "functional"

@dataclass
class Test:
    input: str
    output: str
    testtype: TestType

    def __post_init__(self):
        self.testtype = TestType(self.testtype)
        # if self.testtype == TestType.FUNCTIONAL:
        #     self.input = json.loads(self.input)
        #     self.output = json.loads(self.output)


@dataclass
class LivecodebenchProblem(Problem):
    question_content: str  # Prompt for the problem
    question_title: str  # Title of the problem
    platform: Platform  # Platform the problem is from
    contest_id: str  # Contest ID of the problem
    contest_date: datetime  # Contest date of the problem
    solutions: list[str]
    public_test_cases: list[Test]
    private_test_cases: list[Test]
    difficulty: Difficulty
    starter_code: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def gen_prompt(self) -> str:
        """
        Prompts the LLM to generate a solution to the problem. The solution should be written in a python code block.
        """
        prompt = f"### Question:\n{self.question_content}\n\n"
        if self.starter_code:
            prompt += (
                f"### Format: {PromptConstants.FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
            )
            prompt += f"```python\n{self.starter_code}\n```\n\n"
        else:
            prompt += f"### Format: {PromptConstants.FORMATTING_WITHOUT_STARTER_CODE}\n"
            prompt += "```python\n# YOUR CODE HERE\n```\n\n"
        prompt += f"### Answer: (use the provided format with backticks)\n\n"
        return prompt
    
    def gen_chat_prompt(self) -> List[ChatMessage]:
        """
        Prompt the LLM to generate a solution to the problem in chat format.
        Returns a list of ChatMessage objects.
        """
        # The system message providing the LLM's role
        system_message = ChatMessage(
            role="system",
            content=PromptConstants.SYSTEM_MESSAGE_GENERIC
        )
        
        # The user message containing the formatted question prompt
        user_message = ChatMessage(
            role="user",
            content=self.gen_prompt()
        )
        
        # Return the list of chat messages
        return [system_message, user_message]

    def to_dict(self) -> dict[str, Any]:
        return super().to_dict() | {
            "question_content": self.question_content,
            "question_title": self.question_title,
            "platform": self.platform.value,
            "contest_id": self.contest_id,
            "contest_date": self.contest_date.isoformat(),
            "solutions": self.solutions,
            "public_test_cases": self.unprocess_test_cases(self.public_test_cases),
            "private_test_cases": self.unprocess_test_cases(self.private_test_cases),
            "difficulty": self.difficulty.value,
            "starter_code": self.starter_code,
            "metadata": self.metadata
        }

    @staticmethod
    def process_test_cases(test_cases_data: str) -> list[Test]:
        """
        Processes raw test cases data into a list of Test objects.
        """
        try:
            # Attempt to parse JSON test cases
            test_cases = json.loads(test_cases_data)
        except Exception:
            # Handle compressed or encoded test cases
            test_cases = json.loads(
                pickle.loads(
                    zlib.decompress(
                        base64.b64decode(test_cases_data.encode("utf-8"))
                    )
                )
            )
        return [Test(**test_case) for test_case in test_cases]
    
    @staticmethod
    def unprocess_test_cases(test_cases: list[Test]) -> list[dict]:
        """
        Unprocesses a list of Test objects into dictionary format and takes the value of the testtype attribute.
        """
        return [
            {
                "input": test.input,
                "output": test.output,
                "testtype": test.testtype.value
            }
            for test in test_cases
        ]

    @staticmethod
    def load_problems( # type: ignore
        split: str = "test",
        difficulties: list[str] = ["easy", "medium", "hard"],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Iterator['LivecodebenchProblem']: 
        """
        Loads problems from the hub (like Hugging Face) and filters them by difficulty and start_date.
        """
        
        # Load the dataset
        dataset = load_dataset("livecodebench/code_generation_lite", split=split, trust_remote_code=True)

        # convert start_date and end_date to datetime objects
        start_date_dt = datetime.fromisoformat(start_date) if start_date else None
        end_date_dt = datetime.fromisoformat(end_date) if end_date else None

        for problem in dataset:
            assert isinstance(problem, dict)

            # Filter by difficulty
            if problem['difficulty'] not in difficulties:
                continue

            # Filter by start_date
            problem_date = datetime.fromisoformat(problem['contest_date'])
            if start_date_dt and problem_date < start_date_dt:
                continue

            # Filter by end_date
            if end_date_dt and problem_date > end_date_dt:
                continue

            # Parse platform and difficulty enums
            platform = Platform(problem['platform'])
            difficulty = Difficulty(problem['difficulty'])

            # Process test cases
            public_test_cases = LivecodebenchProblem.process_test_cases(problem['public_test_cases'])
            private_test_cases = LivecodebenchProblem.process_test_cases(problem['private_test_cases'])

            # Process metadata
            metadata: dict = json.loads(problem.get('metadata', '{}'))

            # Create and yield the problem instance
            yield LivecodebenchProblem(
                task_id=problem.get('question_id', ''),
                question_content=problem.get('question_content', ''),
                question_title=problem.get('question_title', ''),
                platform=platform,
                contest_id=problem.get('contest_id', ''),
                contest_date=problem_date,
                solutions=problem.get('solutions', []),
                public_test_cases=public_test_cases,
                private_test_cases=private_test_cases,
                difficulty=difficulty,
                starter_code=problem.get('starter_code', None),
                metadata=metadata,
            )

    def insert_output(self, output_list: list[str], code_list: list[str]) -> dict:
        return {
            "question_title": self.question_title,
            "question_content": self.question_content,
            "platform": self.platform.value,
            "question_id": self.task_id,
            "contest_id": self.contest_id,
            "contest_date": self.contest_date.isoformat(),
            "starter_code": self.starter_code,
            "difficulty": self.difficulty.value,
            "output_list": output_list,
            "code_list": code_list,
        }

    def insert_output_evaluation(
        self,
        output_list: list[str],
        code_list: list[str],
        graded_list: list[bool],
        **kwargs,
    ) -> dict:
        output = self.insert_output(output_list, code_list)
        output["graded_list"] = graded_list
        output["pass@1"] = graded_list.count(True) / len(graded_list)
        for k, v in kwargs.items():
            output[k] = v
        return output

    def get_evaluation_sample(self) -> dict:
        return {
            "input_output": json.dumps(
                {
                    "inputs": [
                        t.input
                        for t in self.public_test_cases + self.private_test_cases
                    ],
                    "outputs": [
                        t.output
                        for t in self.public_test_cases + self.private_test_cases
                    ],
                    "fn_name": self.metadata.get("func_name", None),
                }
            ),
        }
    
    def evaluate(self, solution: str) -> float:
        """
        Returns the fraction of tests that have passed for a given solution to the problem.
        """

        # extract python code from the solution first
        solution = self.extract_python_code(solution)

        # Construct the problem dictionary in the format expected by run_test
        problem_dict = self.get_evaluation_sample()

        # Execute the solution against all test cases using run_test
        logging.debug(f"Executing code:\n\n {solution}")
        results, _ = check_correctness(sample=problem_dict, generation=solution, debug=False, timeout=5)
        logging.debug(f"Results: {results}")
        # results is a list containing booleans (True/False) or error codes (-1, -2).
        # A True result means the test passed; anything else is a fail.

        # Calculate how many tests passed
        num_tests_passed = sum(r is True for r in results)
        total_tests = len(results)

        # Handle the edge case of zero tests
        if total_tests == 0:
            return 0.0
        
        # Return percentage of passed tests
        logging.debug(f"Proportion of tests passed: {num_tests_passed / total_tests}")
        return (num_tests_passed / total_tests)
    
    def extract_python_code(self, output: str) -> str:
        """
        Parses out the contents in the first '```python...```' block.
        Example:
            input:  "Hello world\n```python\nprint('hi')\n```\nSome more text"
            output: "print('hi')"
        """
        start_block = output.find("```python")
        if start_block == -1:
            # return everything if no code block found
            return output

        # Move past '```python' to get to the actual code
        start_code = start_block + len("```python")
        # Find the closing backticks after start_code
        end_block = output.find("```", start_code)
        if end_block == -1:
            # No closing backticks found; take everything after '```python'
            return output[start_code:].strip()

        # Return just the code block content, stripping out extra whitespace
        return output[start_code:end_block].strip()
    
    def parse_output(self, output: str) -> str:
        """
        Trim the output string to remove anything after the first python code block '```python...```',
        inclusive of the block.

        Example:
            input:  "Hello world\n```python\nprint('hi')\n```\nSome more text"
            output: "Hello world\n```python\nprint('hi')\n```"
        """
        # 1) Locate the start of the ```python code block
        start_idx = output.find("```python")
        if start_idx == -1:
            # If there's no ```python block, return the entire string as is
            return output

        # 2) Locate the *next* triple backticks after ```python
        end_idx = output.find("```", start_idx + len("```python"))
        if end_idx == -1:
            # If there's no closing triple backtick, return the entire string
            # (or handle differently if desired)
            return output

        # We want to include the ending backticks themselves in the kept output
        end_idx += 3  # length of '```'

        # 3) Slice the string to keep everything up to the end of the code block
        return output[:end_idx]

    


if __name__ == "__main__":

    # Test loading problems with default settings
    print("Test 1: Load all problems (default settings)")
    problems = LivecodebenchProblem.load_problems(split="test")
    first_problem = next(problems, None)
    if first_problem:
        print("Successfully loaded a problem:")
        print(first_problem.to_dict())
    else:
        print("No problems found.")

    # Test loading problems with a specific difficulty
    print("\nTest 2: Load problems with 'easy' difficulty")
    problems = LivecodebenchProblem.load_problems(split="test", difficulties=["easy"])
    first_problem = next(problems, None)
    if first_problem:
        print("Successfully loaded a problem with 'easy' difficulty:")
        print(first_problem.to_dict())
    else:
        print("No 'easy' problems found.")

    # Test loading problems from a specific start date
    print("\nTest 3: Load problems from October 1, 2024, onwards")
    problems = LivecodebenchProblem.load_problems(
        split="test", start_date="2024-10-01"
    )
    first_problem = next(problems, None)
    if first_problem:
        print("Successfully loaded a problem from October 1, 2024, onwards:")
        print(first_problem.to_dict())
    else:
        print("No problems found from October 1, 2024, onwards.")

    # Test loading problems with combined filters
    print("\nTest 4: Load 'medium' difficulty problems from October 1, 2024, onwards")
    problems = LivecodebenchProblem.load_problems(
        split="test", difficulties=["medium"], start_date="2024-10-01"
    )
    first_problem = next(problems, None)
    if first_problem:
        print("Successfully loaded a 'medium' difficulty problem from October 1, 2024, onwards:")
        print(first_problem.to_dict())
    else:
        print("No 'medium' difficulty problems found from October 1, 2024, onwards.")
    
    # Test loading all problems between "2024-11-1" and "2025-02-1" and printing the number of problems loaded
    print("\nTest 5: Load all problems between November 1, 2024, and February 1, 2025")
    problems = LivecodebenchProblem.load_problems(
        split="test", start_date="2024-11-01", end_date="2025-02-01"
    )
    num_problems = sum(1 for _ in problems)
    print(f"Number of problems loaded: {num_problems}")

    
