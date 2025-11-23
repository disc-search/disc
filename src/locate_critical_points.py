from dataclasses import dataclass
import json
import logging
import string
from typing import Optional
from .tasks.math_equivalence import is_equiv
from .models.llm_models import Llama_31_8B
from .tasks.MATH import MATHTemplate

@dataclass
class Problem:
    problem: str
    solution: str

@dataclass
class ProposedSolution(Problem):
    proposed_solution: str
    score: Optional[float] = None

def reward_function(proposed_solution: ProposedSolution) -> float:
    proposed_answer = MATHTemplate().parse_output(proposed_solution.proposed_solution)
    answer = MATHTemplate().parse_output(proposed_solution.solution)
    if is_equiv(proposed_answer, answer, verbose=False):
        return 1.0
    else:
        return 0.0

def generate_solution(problem: Problem) -> ProposedSolution:
    model = Llama_31_8B()
    prompt = MATHTemplate().gen_prompt(problem.problem)
    responses = model.complete(prompt, max_tokens=300, num_comps=1)
    proposed_solution = MATHTemplate().parse_output(responses[0].content)
    proposed_solution = ProposedSolution(problem=problem.problem, solution=problem.solution, proposed_solution=proposed_solution)
    proposed_solution.score = reward_function(proposed_solution)
    return proposed_solution

def complete_solution(problem: Problem, intermediate_solution: str) -> ProposedSolution:
    '''
    Completes the solution to a problem given an intermediate solution.

    Args:
        problem (Problem): The problem to solve.
        intermediate_solution (str): The intermediate solution to the problem.
    '''
    model = Llama_31_8B()
    prompt = MATHTemplate().gen_prompt(problem.problem)
    prompt += f"\n{intermediate_solution}"
    responses = model.complete(prompt, max_tokens=300, num_comps=1)
    proposed_solution = MATHTemplate().parse_output(responses[0].content)
    proposed_solution = ProposedSolution(problem=problem.problem, solution=problem.solution, proposed_solution=proposed_solution)
    proposed_solution.score = reward_function(proposed_solution)
    return proposed_solution

@dataclass
class DecompStep:
    step_str: str
    variance: float

@dataclass
class DecompReturn:
    generated_solutions: list[ProposedSolution]
    final_decomposition: list[DecompStep]

    def get_joint_solution(self) -> str:
        return "".join([step.step_str for step in self.final_decomposition])



def split_str(s: str, fraction: float) -> Optional[tuple[str, str]]:
    '''
    Splits a string into two parts around the specified fraction of the string. The first part will contain the first `fraction` of the string, up to the nearest word boundary (space or newline). The second part will contain the rest of the string. Returns None if the string cannot be split at the specified fraction.

    Args:
        s (str): The string to split.
        fraction (float): The fraction of the string at which to split.

    Returns:
        tuple[str, str]: The two parts of the split string.
    '''
    # Find the index at which to split the string
    split_index = int(len(s) * fraction)
    # Find the nearest word boundary to the split index
    while s[split_index] not in [" ", "\n"]:
        split_index += 1
        if split_index >= len(s):
            logging.warning(f"Could not split string '{s}' at fraction {fraction}.")
            return None
    return s[:split_index], s[split_index:]

def deviance_based_decomposition(problem: Problem, fraction: float, solution_budget: int, stop_threshold: float = 0.1, stop_sum_score: float = 3.0) -> DecompReturn:
    '''
    Decomposes the problem using a deviance-based, binary search approach recursively.

    Args:
        problem (Problem): The problem to decompose.
        fraction (float): Where to set the midpoint of the binary search (fraction of the solution string).
        solution_budget (int): The maximum number of solutions to generate.
        stop_threshold (float): The threshold at which to stop the decomposition.
    '''

    decomp_return = DecompReturn(generated_solutions=[], final_decomposition=[])

    def decomp_helper(decomposition: list[DecompStep]):
        '''
        We are given a decomposition (list of decomposition steps). We will generate completions (next steps) from the intermediate solution (join of decomposition steps) until we have `stop_k` correct solutions or the budget is exhausted. If the variance of the next step is less than the variance of the previous step, we will split the last 'step' in the decomposition in two according to `fraction` and drop the latter half. Otherwise, we will choose a correct completion (next step), and split the new part of the completion in two according to `fraction` and append the first half to the decomposition.

        Args:
            decomposition (list[DecompStep]): The current decomposition.
        '''
        # first generate completions until the budget is exhausted or we find `stop_k` correct solutions
        sum_score = 0.0
        num_tries = 0
        scores = []
        intermediate_solution = "".join([step.step_str for step in decomposition])
        while len(decomp_return.generated_solutions) < solution_budget and sum_score < stop_sum_score:
            proposed_solution = complete_solution(problem, intermediate_solution)
            decomp_return.generated_solutions.append(proposed_solution)
            num_tries += 1
            sum_score += proposed_solution.score if proposed_solution.score is not None else 0.0
            scores.append(proposed_solution.score)

        # calculate variance of the next and last step
        new_variance = sum([(score - sum_score/num_tries)**2 for score in scores]) / num_tries
        old_variance = decomposition[-1].variance if decomposition else 0.0

        # if search budget is exhausted, no need to continue
        if len(decomp_return.generated_solutions) >= solution_budget:
            # append the last correct completion to the decomposition
            correct_next_str = decomp_return.generated_solutions[-1].proposed_solution
            decomposition.append(DecompStep(step_str=correct_next_str, variance=new_variance))
            return

        # if the variance of the next step is less than the variance of the last step, we will split the last 'step' in the decomposition in two according to `fraction`
        if new_variance < old_variance:
            last_step = decomposition[-1].step_str
            next_two_steps = split_str(last_step, fraction)
            if next_two_steps is None:
                # cannot split the string, so we will stop the decomposition
                correct_next_str = decomp_return.generated_solutions[-1].proposed_solution
                decomposition.append(DecompStep(step_str=correct_next_str, variance=new_variance))
                return
            next_step_1, next_step_2 = next_two_steps
            decomposition[-1] = DecompStep(step_str=next_step_1, variance=old_variance)

        # otherwise, we will choose a correct completion (next step), and split the new part of the completion in two according to `fraction` and append the first half to the decomposition
        else:
            correct_next_str = decomp_return.generated_solutions[-1].proposed_solution
            next_two_steps = split_str(correct_next_str, fraction)
            if next_two_steps is None:
                # cannot split the string, so we will stop the decomposition. append the last correct completion to the decomposition
                decomposition.append(DecompStep(step_str=correct_next_str, variance=new_variance))
                return
            next_step_1, next_step_2 = next_two_steps
            decomposition.append(DecompStep(step_str=next_step_1, variance=new_variance))

        # if the variance of the last step is less than the stop threshold, we will stop the decomposition
        if decomposition[-1].variance < stop_threshold:
            # append next_step_2
            decomposition.append(DecompStep(step_str=next_step_2, variance=0.0))
            return

        return decomp_helper(decomposition)

    # start the decomposition
    decomp_helper(decomposition=decomp_return.final_decomposition)
    return decomp_return



if __name__ == "__main__":
    problem_path = "data/MATH/train/algebra/4.json"
    # load the json problem
    problem = Problem(json.load(open(problem_path))["problem"], json.load(open(problem_path))["solution"])

    
    proposed_solution = generate_solution(problem)
    print(proposed_solution)
    print(proposed_solution.score)
    print(proposed_solution.proposed_solution)

    decomp_return = deviance_based_decomposition(problem, fraction=0.25, solution_budget=100)
    print(decomp_return.get_joint_solution())
    print(decomp_return.generated_solutions)
    print(decomp_return.final_decomposition)
