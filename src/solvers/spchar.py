from collections import defaultdict
from functools import partial
from typing import Optional
import json
from dataclasses import asdict, dataclass

from .base import BaseSolver
from ..headers import Problem, Solver, SolverReturn, DecompSolverReturn, DecompDataPoint


class SpcharSolver(BaseSolver):
    '''
    Decomposes solution based on a special character such as a newline or a period.
    '''

    def __init__(self, max_n: int, special_character: str = '\n', stop_sum_score: float = 3.0, **kwargs):
        '''
        Args:
            max_n: The maximum number of completions to generate before stopping
            special_character: The special character to use to decompose the solution
        '''
        super().__init__(**kwargs)
        self.max_n = max_n
        # replace \\n with \n
        if special_character == '\\n':
            special_character = '\n'
        self.special_character = special_character
        self.stop_sum_score = stop_sum_score

    def load_json(self, path: str):
        with open(path, 'r') as f:
            return json.load(f)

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
                    corresponding_step=''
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
                # Parse out the text before the special character (inclusive) of the best completion and append it to the partial solution
                best_completion = best_completion_reward[0]
                split_index = best_completion.find(self.special_character)
                # fine first index of newline character
                # split_index = best_completion.find('\n')
                if split_index == -1:
                    partial_solution_steps.append(best_completion)
                    # change the corresponding step of the data points
                    for point in points_to_add:
                        point.corresponding_step = best_completion
                    data_points.extend(points_to_add)
                    self.logger.info(f'No special character {repr(self.special_character)} found in completion, cannot split further: {repr(best_completion)}')
                    # print(repr(best_completion))
                    # raise Exception('No special character found in completion')
                    break
                else:
                    partial_solution_steps.append(best_completion[:split_index + 1])
                    # change the corresponding step of the data points
                    for point in points_to_add:
                        point.corresponding_step = best_completion[:split_index + 1]
                    data_points.extend(points_to_add)

        output.final_partition = partial_solution_steps
        output.data_points = [asdict(point) for point in data_points]
        final_answer = ''.join(partial_solution_steps)
        # count number of special characters in the final answer as the number of steps
        output.total_partition_steps = final_answer.count(self.special_character)
        return output
