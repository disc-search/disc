'''
Adapted from https://github.com/hendrycks/apps/blob/main/eval/generate_gpt_codes.py
'''

import io
import json
import random
from dataclasses import field, dataclass
from typing import Any, Optional, List, Iterator
import logging


from ...headers import Problem, ChatMessage

from datasets import load_dataset
from .reindent import run as run_reindent
from transformers import AutoTokenizer, AutoModelWithLMHead, AutoModelForCausalLM

# for timing and debugging
from datetime import datetime, date
from tqdm import tqdm
from .test_one_solution import check_correctness


def reindent_code(codestr):
    """
    Given code string, reindent it in the same way that the
    Github dataset was indented
    """
    codestr = io.StringIO(codestr)
    ret = io.StringIO()

    run_reindent(
        codestr, 
        ret, 
        config = {
            "dry-run": False,
            "help": False,
            "to": 10,
            "from": -1,
            "tabs": True,
            "encoding": "utf-8",
            "is-tabs": False,
            "tabsize": 10,
            "all-tabs": False
        }
    )

    return ret.getvalue()

def generate_prompt(args, test_case, prompt, solutions, tokenizer, starter_code=None):
    _input = "\nQUESTION:\n"
    data = prompt
    _input += data
    if starter_code != None:
        data = starter_code
        data = "\n" + data #+ "\n"
        _input += data
    else:
        #_input += "\n\n"
        pass

    data = test_case
    if not data.get("fn_name"):
        _input += "\nUse Standard Input format"#\n"
    else:
        _input += "\nUse Call-Based format"#\n"
    
    _input += "\nANSWER:\n"

    if args.peeking > 0.0:
        # Need to do some peeking. 

        # Read one example solution
        sols = solutions

        # Choose the shortest solution for the model to use.
        # This is so we can conserve tokens (1024 max)
        # sample_sol = min(sols, key=len)

        # # Add args.peeking% of that solution to the prompt
        # sample_sol_token_ids = tokenizer.encode(sample_sol, verbose=False)
        # num_to_keep = int(len(sample_sol_token_ids) * args.peeking)
        # sample_sol_token_ids = sample_sol_token_ids[:num_to_keep]
        # _input += tokenizer.decode(sample_sol_token_ids)

        # Alternatively take a random solution
        sample_sol = random.choice(sols)
        rand_sol = reindent_code(sample_sol)
        rand_sol = tokenizer.encode(rand_sol, verbose=False)
        tokens_taken = int(args.peek_frac * len(rand_sol))
        rand_sol = rand_sol[:tokens_taken]
        _input += tokenizer.decode(rand_sol)
    else:
        sample_sol = None

    return _input, sample_sol

@dataclass
class APPSProblem(Problem):
    question: str # Prompt for the problem
    solutions: list[str]
    inputs: list
    outputs: list
    difficulty: str
    starter_code: Optional[str] = None
    fn_name: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return super().to_dict() | {
            "question": self.question,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "fn_name": self.fn_name,
            "difficulty": self.difficulty,
            "problem_id": self.task_id
        }
    
    def evaluate(self, solution: str) -> float:
        """
        Returns the fraction of tests that have passed for a given solution to the problem.
        """

        # extract python code from the solution first
        solution = self.extract_python_code(solution)

        # Construct the problem dictionary in the format expected by run_test
        problem_dict = {
            "input_output": {
                "inputs": self.inputs,
                "outputs": self.outputs,
                "fn_name": self.fn_name,
            }
        }

        # Execute the solution against all test cases using run_test
        logging.debug(f"Executing code:\n\n {solution}")
        results = check_correctness(problem=problem_dict, generation=solution, debug=False, timeout=5)
        logging.debug(f"Results: {results}")
        # results is a list containing booleans (True/False) or error codes (-1, -2).
        # A True result means the test passed; anything else is a fail.

        # Calculate how many tests passed
        num_tests_passed = sum(r is True for r in results)
        total_tests = len(self.inputs)

        # Handle the edge case of zero tests
        if total_tests == 0:
            return 0.0
        
        # Return percentage of passed tests
        logging.debug(f"Proportion of tests passed: {num_tests_passed / total_tests}")
        return (num_tests_passed / total_tests)

    def gen_prompt(self) -> str:
        """
        Prompts the LLM to generate a solution to the problem, ignoring peeking.
        """
        # Prepare the question portion
        prompt_str = "\nQUESTION:\n"
        prompt_str += self.question  # assuming self.question holds the problem statement

        # Optionally add starter code
        if self.starter_code:
            prompt_str += "\n" + self.starter_code

        # Decide the format based on fn_name
        # We'll mimic the logic from generate_prompt to produce "Use Standard Input format" or "Use Call-Based format"
        if not self.fn_name:
            prompt_str += "\nUse Standard Input format and write python code in a ```python...``` code block."
        else:
            prompt_str += "\nUse Call-Based format and write python code in a ```python...``` code block."

        # End with an ANSWER prompt
        prompt_str += "\nANSWER:\n"

        return prompt_str
    
    def gen_chat_prompt(self) -> List[ChatMessage]:
        """
        Prompt the LLM to generate a solution to the problem in chat format.
        Returns a list of ChatMessage objects.
        """
        # Optionally, include a system message to guide the assistant’s overall behavior
        system_message = ChatMessage(
            role="system",
            content=(
                "You are a helpful coding assistant. "
                "Provide clear, correct, and well-explained Python solutions. "
                # "Ask clarifying questions if needed."
            )
        )

        # Build the user prompt content
        user_content = "\nQUESTION:\n" + self.question

        if self.starter_code:
            user_content += "\n" + self.starter_code

        # Decide the format based on fn_name
        if not self.fn_name:
            user_content += "\nUse Standard Input format"
        else:
            user_content += "\nUse Call-Based format"

        # End with an ANSWER prompt
        user_content += "\nANSWER:\n"

        user_message = ChatMessage(role="user", content=user_content)

        # Return a list of messages (system + user)
        return [system_message, user_message]

    STOP_STRINGS: tuple[str, ...] = tuple()

    def parse_output(self, output: str) -> str:
        """
        Trim the output string to remove anything after the **last** python code block '```python...```',
        inclusive of the block.
        """
        # 1) Locate the last occurrence of the ```python code block
        start_idx = output.rfind("```python")
        if start_idx == -1:
            return output

        # 2) Locate the next triple backticks after that
        end_idx = output.find("```", start_idx + len("```python"))
        if end_idx == -1:
            return output

        end_idx += 3  # include the closing ```
        return output[:end_idx]

    def extract_python_code(self, output: str) -> str:
        """
        Parses out the contents in the **last** '```python...```' block.
        """
        start_block = output.rfind("```python")
        if start_block == -1:
            return output

        start_code = start_block + len("```python")
        end_block = output.find("```", start_code)
        if end_block == -1:
            return output[start_code:].strip()

        return output[start_code:end_block].strip()


    @staticmethod
    def load_problems(split: str, difficulties: List[str] = ["competition", "introductory", "interview"]) -> Iterator['APPSProblem']: # type: ignore
        '''
        Loads problems from the hub (like Hugging Face)
        '''
        dataset = load_dataset("codeparrot/apps", split=split, difficulties=difficulties)

        for problem in dataset:
            assert isinstance(problem, dict)
            # Parse problem fields
            question = problem.get("question", "")
            # attempt to json load the solutions. If cannot just load []
            solutions_str = problem.get("solutions", "[]")
            if not solutions_str.strip():  # Check for empty or whitespace strings
                solutions_str = "[]"
            try:
                solutions = json.loads(solutions_str)
            except json.JSONDecodeError as e:
                print(f"Failed to decode solutions: {solutions_str}")
                solutions = []

            input_output = json.loads(problem.get("input_output", "[]"))
            starter_code = problem.get("starter_code", None)
            difficulty = problem.get("difficulty", None)
            problem_id = problem.get("problem_id", None)

            # Convert input-output pairs to separate inputs and outputs lists
            inputs = input_output["inputs"]
            outputs = input_output["outputs"]
            fn_name = input_output.get("fn_name", None)

            # Create an class instance
            yield APPSProblem(
                task_id=problem_id,
                question=question,
                solutions=solutions,
                inputs=inputs,
                outputs=outputs,
                starter_code=starter_code,
                fn_name=fn_name,
                difficulty=difficulty
            )

@dataclass
class APPSvalidationProblem(APPSProblem):
    """
    Uses self generated validation tests as ORM instead of ground truth input output pairs.
    """
    test_inputs: list[str] = field(default_factory=list)
    test_outputs: list[str] = field(default_factory=list)
    best_validation_score: float = -float("inf")

    def gen_aux_chat_prompt(self) -> List[ChatMessage]:
        """
        Prompt the LLM to generate a input-output test cases for the problem in chat format.
        Returns a list of ChatMessage objects.
        """
        # Optionally, include a system message to guide the assistant’s overall behavior
        system_message = ChatMessage(
            role="system",
            content=(
                "You are a helpful coding assistant. "
                "Provide diverse, accurate, and well-structured test inputs and outputs for the given problem that can be used to evaluate solution correctness. "
                # "Ask clarifying questions if needed."
            )
        )

        # Build the user prompt content
        user_content = "\nQUESTION:\n" + self.question

        if self.starter_code:
            user_content += "\n" + self.starter_code

        # add formatting instructions
        user_content += "\n\nGenerate a detailed list of diverse test inputs, step-by-step explanations on how to derive the expected test outputs from each input, and the corresponding test outputs. Ensure the structure and format precisely match the provided example.\n"

        # Decide the format based on fn_name
        if not self.fn_name:
            user_content += "\nUse Standard Input format"
            # add standard input format example
            user_content += """
Example:

## Test inputs and outputs

Input
1
2

Derivation
The product of 1 and 2 is 2. The sum of 1 and 2 is 3. Thus if we input 1 and 2, the output should be [2, 3].

Output
2
3

Input
2
4

Derivation
The product of 2 and 4 is 8. The sum of 2 and 4 is 6. Thus if we input 2 and 4, the output should be [8, 6].

Output
8
6

Input
3
5

Derivation
The product of 3 and 5 is 15. The sum of 3 and 5 is 8. Thus if we input 3 and 5, the output should be [15, 8].

Output
15
8

## Combined as json dictionary
{
    "test_inputs": ["1\\n2\\n", "2\\n4\\n", "3\\n5\\n"],
    "test_outputs": ["2\\n3\\n", "8\\n6\\n", "15\\n8\\n"]
}
"""
        else:
            user_content += "\nUse Call-Based format"
            # add call based format example
            user_content += """
Example:

## Test inputs and outputs

Input
[1, 2]

Derivation
The product of 1 and 2 is 2. The sum of 1 and 2 is 3. Thus if we input 1 and 2, the output should be 1.

Output
1

Input
[2, 4]

Derivation
The product of 2 and 4 is 8. The sum of 2 and 4 is 6. Thus if we input 2 and 4, the output should be 2.

Output
2

Input
[3, 5]

Derivation
The product of 3 and 5 is 15. The sum of 3 and 5 is 8. Thus if we input 3 and 5, the output should be 1.

Output
1

## Combined as json dictionary
{
    "test_inputs": [[1, 2], [2, 4], [3, 5]],
    "test_outputs": [1, 2, 1]
}
"""
        
        user_message = ChatMessage(role="user", content=user_content)

        # Return a list of messages (system + user)
        return [system_message, user_message]
    
    def parse_aux_output(self, output: str) -> dict:
        """
        Parses out the last json style dictionary in the output string.
        """
        # Find the last python dictionary in the output string
        start_idx = output.rfind("{")
        end_idx = output.rfind("}") + 1

        # Return the dictionary as a Python object
        return json.loads(output[start_idx:end_idx])
    
    def evaluate(self, solution: str) -> float:
        """
        Returns the fraction of tests that have passed for a given solution to the problem.
        """

        # test against groundtruth first
        groundtruth_score = super().evaluate(solution)
        if groundtruth_score >= 1.0:
            return groundtruth_score
        
        # otherwise test against validation tests

        # extract python code from the solution first
        solution = self.extract_python_code(solution)

        # Construct the problem dictionary in the format expected by run_test
        problem_dict = {
            "input_output": {
                "inputs": self.test_inputs,
                "outputs": self.test_outputs,
                "fn_name": self.fn_name,
            }
        }

        # Execute the solution against all test cases using run_test
        logging.debug(f"Executing code:\n\n {solution}")
        results = check_correctness(problem=problem_dict, generation=solution, debug=False, timeout=5)
        logging.debug(f"Results: {results}")
        # results is a list containing booleans (True/False) or error codes (-1, -2).
        # A True result means the test passed; anything else is a fail.

        # Calculate how many tests passed
        num_tests_passed = sum(r is True for r in results)
        total_tests = len(self.test_inputs)

        # Handle the edge case of zero tests
        if total_tests == 0:
            return 0.0
        
        # Return percentage of passed tests
        logging.debug(f"Proportion of tests passed: {num_tests_passed / total_tests}")

        validation_score = num_tests_passed / total_tests
        
        if validation_score >= 1.0:
            validation_score = 0.999999 # we will give the solver the benefit of doubt and allow it to continue solving even if it passes all tests until it finds a solution that also passes all ground truth tests or runs out of budget

        return validation_score

    @staticmethod
    def load_problems(split: str, difficulties: List[str] = ["competition", "introductory", "interview"], from_file_path: Optional[str] = None) -> Iterator['APPSvalidationProblem']: # type: ignore
        '''
        Loads problems from the hub (like Hugging Face) or from a jsonl file if from_file_path is provided
        '''
        if from_file_path:
            # open the jsonl file and load the problems
            with open(from_file_path, "r") as f:
                for line in f:
                    problem = json.loads(line)
                    # Parse problem fields
                    question = problem.get("question", "")
                    solutions = json.loads(problem.get("solutions", "[]"))
                    starter_code = problem.get("starter_code", None)
                    difficulty = problem.get("difficulty", None)
                    problem_id = problem.get("problem_id", None)
                    test_inputs = problem.get("test_inputs", [])
                    test_outputs = problem.get("test_outputs", [])
                    inputs = problem.get("inputs", [])
                    outputs = problem.get("outputs", [])
                    fn_name = problem.get("fn_name", None)

                    # Create an class instance
                    yield APPSvalidationProblem(
                        task_id=problem_id,
                        question=question,
                        solutions=solutions,
                        inputs=inputs,
                        outputs=outputs,
                        starter_code=starter_code,
                        fn_name=fn_name,
                        difficulty=difficulty,
                        test_inputs=test_inputs,
                        test_outputs=test_outputs
                    )
        else:
            dataset = load_dataset("codeparrot/apps", split=split, difficulties=difficulties)

            for problem in dataset:
                assert isinstance(problem, dict)
                # Parse problem fields
                question = problem.get("question", "")
                solutions = json.loads(problem.get("solutions", "[]"))
                input_output = json.loads(problem.get("input_output", "[]"))
                starter_code = problem.get("starter_code", None)
                difficulty = problem.get("difficulty", None)
                problem_id = problem.get("problem_id", None)

                # Convert input-output pairs to separate inputs and outputs lists
                inputs = input_output["inputs"]
                outputs = input_output["outputs"]
                fn_name = input_output.get("fn_name", None)

                test_inputs = problem.get("test_inputs", [])
                test_outputs = problem.get("test_outputs", [])

                # Create an class instance
                yield APPSvalidationProblem(
                    task_id=problem_id,
                    question=question,
                    solutions=solutions,
                    inputs=inputs,
                    outputs=outputs,
                    starter_code=starter_code,
                    fn_name=fn_name,
                    difficulty=difficulty,
                    test_inputs=test_inputs,
                    test_outputs=test_outputs
                )