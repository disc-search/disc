from typing import Generic
from .base import BaseSolver
from ..headers import Problem, Solver, SolverReturn


class SimpleSolver(BaseSolver):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _solve(self, problem: Problem) -> SolverReturn:
        '''
        Generates one completion and returns it
        '''
        completions: list[str] = []
        prompt = problem.gen_prompt()
        output = SolverReturn()

        responses = self.model.complete(input=prompt, num_comps=1, temperature=self.temperature, stop_strs=problem.get_stop_strs())
        proposed_answer = problem.parse_output(responses[0].content)
        completions.append(proposed_answer)

        output.best_answer = proposed_answer
        output.generated_answers = completions
        # breakpoint()
        return output
