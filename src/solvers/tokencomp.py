from collections import defaultdict
from enum import Enum
from functools import partial
from typing import Optional
import json
from dataclasses import asdict, dataclass
from transformers import AutoTokenizer
import tiktoken

from .base import BaseSolver
from ..headers import Problem, Solver, SolverReturn, DecompSolverReturn, DecompDataPoint


class TokencompSolver(BaseSolver):
    '''
    Decomposes solution with each token as a step.
    '''

    class TokenizerType(Enum):
        HF = 'hf'
        TIKTOKEN = 'tiktoken'

    def __init__(self, max_n: int, tokenizer_type: str, tokenizer_name: str, stop_sum_score: float = 3.0, **kwargs):
        '''
        Args:
            max_n: The maximum number of completions to generate before stopping
            special_character: The special character to use to decompose the solution
        '''
        super().__init__(**kwargs)
        self.max_n = max_n
        self.stop_sum_score = stop_sum_score
        if tokenizer_type == self.TokenizerType.HF.value:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            self.tokenizer_type = self.TokenizerType.HF
        elif tokenizer_type == self.TokenizerType.TIKTOKEN.value:
            self.tokenizer = tiktoken.encoding_for_model(tokenizer_name)
            self.tokenizer_type = self.TokenizerType.TIKTOKEN
        else:
            raise ValueError(f'Invalid tokenizer type: {tokenizer_type}')

    def load_json(self, path: str):
        with open(path, 'r') as f:
            return json.load(f)
        
    def tokenize(self, text: str) -> list[str]:
        if self.tokenizer_type == self.TokenizerType.HF:
            assert isinstance(self.tokenizer, AutoTokenizer), 'Invalid tokenizer type'
            return self.tokenizer.tokenize(text) # type: ignore
        elif self.tokenizer_type == self.TokenizerType.TIKTOKEN:
            token_ids = self.tokenizer.encode(text)
            return [self.tokenizer.decode([token_id]) for token_id in token_ids]
        else:
            raise ValueError('Invalid tokenizer type')


    def _solve(self, problem: Problem) -> SolverReturn:
        '''
        Generates completions step by step until the problem is solved or the max number of completions is reached.

        Returns:
            SolverReturn: The best completion and the completions generated along the way.
            SolverReturn.extra_kwargs['partial_solution_steps']: Each step in the partitioned solution.
        '''
        prompt = problem.gen_prompt()
        output = DecompSolverReturn()
        partial_solution_steps = [] # records the steps of the partial solution
        data_points: list[DecompDataPoint] = []

        # Generate completions step by step until the problem is solved or the maximum number of completions is reached
        while True:
            sum_score = 0.0
            exit_loop = False
            best_completion_reward = (None, -float('inf'))
            partial_solution = ''.join(partial_solution_steps)
            points_to_add: list[DecompDataPoint] = []

            # Generate completions until stop sum score is reached
            while sum_score < self.stop_sum_score:
                responses = self.model.complete(
                    input=prompt + partial_solution,
                    num_comps=1,
                    temperature=self.temperature,
                    stop_strs=problem.get_stop_strs()
                )
                proposed_completion = problem.parse_output(responses[0].content)
                proposed_answer = partial_solution + proposed_completion
                output.generated_answers.append(proposed_answer)

                # Evaluate the completion using the problem's reward function
                reward = problem.evaluate(proposed_answer)
                sum_score += reward
                
                # add data point
                points_to_add.append(DecompDataPoint(
                    completion=proposed_completion,
                    reward=reward,
                    partial_solution_steps=partial_solution_steps.copy(),
                    corresponding_step=proposed_completion
                ))
                
                if reward > best_completion_reward[1]:
                    output.best_answer = proposed_answer
                    best_completion_reward = (proposed_completion, reward)
                
                if reward == 1.0:
                    exit_loop = True
                    break

                # if more than max_n completions are generated, exit the loop
                if len(output.generated_answers) >= self.max_n:
                    exit_loop = True
                    break

            assert best_completion_reward[0] is not None, 'No completions were generated'

            if exit_loop:
                # Append the best completion to the partial solution as the next step
                partial_solution_steps.append(best_completion_reward[0])
                # change the corresponding step of the data points
                for point in points_to_add:
                    point.corresponding_step = best_completion_reward[0]
                data_points.extend(points_to_add)
                break
            else:
                # get the best completion
                best_completion = best_completion_reward[0]
                tokenized_best_completion: list[str] = self.tokenize(best_completion)
                # if tokenized_best_completion is empty, exit the loop. This means that there are no next steps
                if tokenized_best_completion:
                    # append first item in tokenized_best_completion
                    partial_solution_steps.append(tokenized_best_completion[0])
                    # change the corresponding step of the data points
                    for point in points_to_add:
                        point.corresponding_step = tokenized_best_completion[0]
                data_points.extend(points_to_add)

        output.final_partition = partial_solution_steps
        output.data_points = [asdict(point) for point in data_points]
        final_answer = ''.join(partial_solution_steps)
        # count number of tokens in final answer
        output.total_partition_steps = len(self.tokenize(final_answer))
        return output
