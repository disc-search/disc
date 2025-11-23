from typing import Generic, Optional
import json
from dataclasses import asdict, dataclass

from .base import BaseSolver
from ..headers import Problem, Solver, SolverReturn, DecompSolverReturn, DecompDataPoint


class BoNSolver(BaseSolver):

    SCATTER_PREAMBLE_DIRECTORY = 'data/scatter_preamble'

    def __init__(self, max_n: int, scatter_preamble_name: Optional[str] = None, **kwargs):
        '''
        Args:
            max_n: The maximum number of completions to generate before stopping
            scatter_preamble_name: The name of the scatter preamble to use, which is the name of the json file under the SCATTER_PREAMBLE_DIRECTORY directory. If None, no scatter preamble is used.
        '''
        super().__init__(**kwargs)
        self.max_n = max_n

        if scatter_preamble_name is not None:
            # load the scatter preamble
            scatter_preamble_path = f'{self.SCATTER_PREAMBLE_DIRECTORY}/{scatter_preamble_name}.json'
            self.scatter_prompts = self.load_json(scatter_preamble_path)["prompts"]
        else:
            self.scatter_prompts = None

    def load_json(self, path: str):
        with open(path, 'r') as f:
            return json.load(f)

    def _solve(self, problem: Problem) -> SolverReturn:
        '''
        Generates completions until the problem is solved or the max number of completions is reached.
        '''
        completions: list[str] = []
        prompt = problem.gen_prompt()
        output = DecompSolverReturn()
        best_reward = -float('inf')
        data_points: list[DecompDataPoint] = []

        # Generate completions until the problem is solved or the maximum number of completions is reached
        for i in range(self.max_n):

            # Use a scatter preamble if one is provided
            if self.scatter_prompts is not None:
                preamble = self.scatter_prompts[i % len(self.scatter_prompts)]
            else:
                preamble = ''

            responses = self.model.complete(
                input=preamble + '\n\n' + prompt,
                num_comps=1,
                temperature=self.temperature,
                stop_strs=problem.get_stop_strs()
            )
            proposed_answer = problem.parse_output(responses[0].content)
            completions.append(proposed_answer)

            # Evaluate the completion using the problem's reward function
            reward = problem.evaluate(proposed_answer)

            data_points.append(DecompDataPoint(
                completion=proposed_answer,
                reward=reward,
                partial_solution_steps=[],
                corresponding_step=proposed_answer
            ))

            if reward == 1.0:
                output.best_answer = proposed_answer
                break
            elif reward > best_reward:
                output.best_answer = proposed_answer
                best_reward = reward

        output.generated_answers = completions
        output.total_partition_steps = 1
        output.final_partition = [output.best_answer]
        output.data_points = [asdict(point) for point in data_points]
        return output
