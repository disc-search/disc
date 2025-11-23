from dataclasses import dataclass, field
import json
import logging
from math import sqrt
from re import split
import string
from typing import Optional
from enum import Enum
from numpy import average, mean
from sklearn import decomposition
import random
import numpy as np

from .llm_models.open_ai import GPT35, GPT4oMini
from .llm_models.hugging_face import Llama_31_8B
from .tasks.MATH import MATHProblem
from .tasks.apps import APPSProblem
from .headers import ChatModel, CompletionModel, Problem, ChatMessage, DecompDataPoint
from .tree import Tree, Node


class SplitMetric(Enum):
    VARIANCE = "variance"
    MEAN = "mean"
    NEGMEAN = "negmean"
    ADVANTAGE = "advantage"
    ZSCORE = "zscore"
    CONTRIBUTION = "contribution"
    RANDOM = "random"
    MEANSTD = "meanstd"
    NEGMEANSTD = "negmeanstd"
    NEGZSCORE = "negzscore"
    

@dataclass
class ProposedSolution:
    problem: Problem
    solution: str
    completion: str
    score: Optional[float] = None

def complete_solution(problem: Problem, intermediate_solution: str, model: ChatModel | CompletionModel) -> ProposedSolution:
    '''
    Completes the solution to a problem given an intermediate solution.
    '''
    if isinstance(model, ChatModel):
        chat_prompt = problem.gen_chat_prompt()
        # add intermediate solution as 'assistant' chat message
        intermediate_message = ChatMessage(content=intermediate_solution, role="assistant")
        chat_prompt.append(intermediate_message)
        responses = model.chat(chat_prompt, num_comps=1)

    elif isinstance(model, CompletionModel):
        prompt = problem.gen_prompt()
        prompt += f"\n{intermediate_solution}"
        responses = model.complete(prompt, num_comps=1)
    
    completion = responses[0].content

    logging.debug(f"Intermediate solution:\n\n {intermediate_solution}")
    logging.debug(f"Model completion:\n\n {completion}")
    # combine intermediate solution with the model's response
    combined_solution = intermediate_solution + completion
    # parse combined solution
    proposed_solution = problem.parse_output(combined_solution)

    score = problem.evaluate(proposed_solution)
    proposed_solution = ProposedSolution(problem=problem, solution=proposed_solution, score=score, completion=completion)
    return proposed_solution

@dataclass
class DecompStep:
    step_str: str
    variance: float
    mean_score: float
    max_advantage: float

@dataclass
class DecompReturn:
    generated_solutions: list[ProposedSolution]
    final_decomposition: list[DecompStep]
    data_points: list[DecompDataPoint]

    def get_joint_solution(self) -> str:
        return "".join([step.step_str for step in self.final_decomposition])
    
    def get_generated_solutions(self) -> list[str]:
        return [solution.solution for solution in self.generated_solutions]

def split_str(s: str, fraction: float) -> Optional[tuple[str, str]]:
    '''
    Splits a string into two parts around the specified fraction of the string.
    Returns None if the string cannot be split at the specified fraction.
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

def dynamic_decomposition(
    problem: Problem,
    model: ChatModel | CompletionModel,
    alpha_fraction: float, # split amount if splitting the best next step
    solution_budget: int,
    stop_threshold: float = -float("inf"),
    stop_sum_score: float = 3.0,
    stop_if_solved: bool = False,
    split_metric: SplitMetric = SplitMetric.MEAN,  # Renamed from split_method
    beta_fraction: float = -1.0 # split amount if splitting the last step
) -> DecompReturn:
    '''
    Decomposes the problem using a deviance-based, binary search approach recursively.
    If `stop_if_solved` is True, the decomposition halts as soon as a solution with score >= 1.0 is found.
    '''
    if beta_fraction == -1.0:
        beta_fraction = alpha_fraction

    decomp_return = DecompReturn(generated_solutions=[], final_decomposition=[], data_points=[])

    def decomp_helper(decomposition: list[DecompStep]):
        sum_score = 0.0
        num_tries = 0
        scores = []
        intermediate_solution = "".join([step.step_str for step in decomposition])
        best_solution = None
        best_score = -float("inf")
        points_to_add: list[DecompDataPoint] = []

        # 1) Generate completions
        while len(decomp_return.generated_solutions) < solution_budget and sum_score < stop_sum_score:
            proposed_solution = complete_solution(
                problem=problem,
                intermediate_solution=intermediate_solution,
                model=model
            )
            decomp_return.generated_solutions.append(proposed_solution)
            num_tries += 1
            proposed_score = proposed_solution.score if proposed_solution.score is not None else 0.0
            sum_score += proposed_score
            scores.append(proposed_score)
            points_to_add.append(DecompDataPoint(completion=proposed_solution.completion, reward=proposed_score, partial_solution_steps=[step.step_str for step in decomposition], corresponding_step=''))

            # Update best completion
            if proposed_score > best_score:
                best_solution = proposed_solution
                best_score = proposed_score

            # Halt if solved
            if stop_if_solved and proposed_solution.score is not None and proposed_solution.score >= 1.0:
                new_mean = sum_score / num_tries
                new_variance = sum((score - new_mean) ** 2 for score in scores) / num_tries
                new_max_advantage = max(scores) - new_mean
                decomposition.append(
                    DecompStep(step_str=proposed_solution.completion, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage)
                )
                for point in points_to_add:
                    point.corresponding_step = proposed_solution.completion
                decomp_return.data_points.extend(points_to_add)
                return
        
        best_next_step = best_solution.completion if best_solution is not None else ""
        # change the corresponding step of the data points
        for point in points_to_add:
            point.corresponding_step = best_next_step
        decomp_return.data_points.extend(points_to_add)

        # 2) If no solutions were generated, we can't proceed
        if num_tries == 0:
            return

        # 3) Calculate new metrics
        new_mean = sum_score / num_tries
        new_variance = sum((score - new_mean) ** 2 for score in scores) / num_tries
        new_max_advantage = max(scores) - new_mean
        new_zscore = new_max_advantage / sqrt(new_variance) if new_variance > 0 else float("inf")
        new_contribution = best_solution.score - mean(scores) if best_solution is not None else 0.0 # type: ignore

        # Retrieve old metrics from the last step if it exists
        old_variance = decomposition[-1].variance if decomposition else 0.0
        old_mean = decomposition[-1].mean_score if decomposition else float("inf")
        old_max_advantage = decomposition[-1].max_advantage if decomposition else 1.0
        old_zscore = old_max_advantage / sqrt(old_variance) if old_variance > 0 else float("inf")
        old_contribution = mean(scores) - old_mean if decomposition else -float("inf")

        # 4) If solution budget is exhausted, append best next step and end
        if len(decomp_return.generated_solutions) >= solution_budget:
            decomposition.append(
                DecompStep(step_str=best_next_step, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage)
            )
            return

        # --- NEW SPLIT LOGIC DEPENDING ON 'split_metric' ---
        if not decomposition:
            # If this is the first step, we must split the next step
            condition = False
        elif split_metric == SplitMetric.VARIANCE:
            # We mirror the original condition: if new_variance < old_variance, split the last step;
            # otherwise, split the best next step.
            condition = (new_variance < old_variance)
        elif split_metric == SplitMetric.MEAN:  # split_metric == "mean"
            # If the new mean is higher than the old mean, split the last step;
            # otherwise, split the best next step.
            # This way we always split the step that has the lower mean score.
            condition = (new_mean > old_mean)
        elif split_metric == SplitMetric.NEGMEAN:
            # If the new mean is lower than the old mean, split the last step;
            # otherwise, split the best next step.
            # This way we always split the step that has the higher mean score.
            condition = (new_mean < old_mean)
        elif split_metric == SplitMetric.ADVANTAGE:
            # If the new max advantage is higher than the old max advantage, split the last step;
            # otherwise, split the best next step.
            # This way we always split the step that has the lower max advantage.
            condition = (new_max_advantage > old_max_advantage)
        elif split_metric == SplitMetric.ZSCORE:
            # split the step the lower z-score
            # where z-score = (max_advantage) / std = (maximum reward - mean reward) / std
            condition = (new_zscore > old_zscore)
        elif split_metric == SplitMetric.NEGZSCORE:
            # split the step with the higher z-score
            condition = (new_zscore < old_zscore)
        elif split_metric == SplitMetric.CONTRIBUTION:
            # split the step with the higher contribution
            condition = (new_contribution < old_contribution)
        elif split_metric == SplitMetric.RANDOM:
            # randomly select the step to split (unless decomposition[-1] is empty)
            condition = random.choice([True, False])
        elif split_metric == SplitMetric.MEANSTD:
            # split the step with the lower mean + std * \sqrt{\log{solution_budget-len(decomp_return.generated_solutions)}}
            condition = (new_mean + sqrt(new_variance) * sqrt(np.log(solution_budget - len(decomp_return.generated_solutions))) > old_mean + sqrt(old_variance) * sqrt(2 * np.log(solution_budget - len(decomp_return.generated_solutions))))
        elif split_metric == SplitMetric.NEGMEANSTD:
            # split the step with the lower mean - std * \sqrt{\log{solution_budget-len(decomp_return.generated_solutions)}}
            condition = (new_mean + sqrt(new_variance) * sqrt(np.log(solution_budget - len(decomp_return.generated_solutions))) < old_mean + sqrt(old_variance) * sqrt(np.log(solution_budget - len(decomp_return.generated_solutions))))
        

        if condition:
            # 4a) Try splitting the last step
            last_step = decomposition[-1].step_str
            next_two_steps = split_str(last_step, beta_fraction)
            if next_two_steps is not None:
                next_step_1, next_step_2 = next_two_steps
                # Overwrite the last step with the first split
                decomposition[-1] = DecompStep(step_str=next_step_1, variance=old_variance, mean_score=old_mean, max_advantage=old_max_advantage)
            else:
                # if we cannot split the last step, we will split the best next step instead
                condition = False

        if not condition:
            # 4b) Split the best next step
            next_two_steps = split_str(best_next_step, alpha_fraction)
            if not next_two_steps:
                # Cannot split, so just append the last solution
                decomposition.append(
                    DecompStep(step_str=best_next_step, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage)
                )
            else:
                next_step_1, next_step_2 = next_two_steps
                decomposition.append(
                    DecompStep(step_str=next_step_1, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage)
                )

        # 5) Check if we should stop due to low variance
        # if decomposition[-1].variance < stop_threshold:
        #     # Append the second half of the split and end
        #     decomposition.append(
        #         DecompStep(step_str=next_step_2, variance=0.0, mean_score=0.0, max_advantage=0.0)
        #     )
        #     return

        # 6) Otherwise, recursively continue
        return decomp_helper(decomposition)

    # Start recursion
    decomp_helper(decomposition=decomp_return.final_decomposition)
    return decomp_return

@dataclass
class DecompNode(Node):
    '''
    A node with some additional fields for decomposition purposes.
    '''
    decomposition: list[DecompStep] = field(default_factory=list)
    child_scores: list[float] = field(default_factory=list)
    completion: str = ""
    stop_sum_score: float = 1.0

    def wants_children(self) -> bool:
        '''
        Determines whether to sample more completions at the given node.

        We should stop (and sample more) if any of the following are true at the node:
        - We have not sampled enough times for stop_sum_score to be reached
        '''
        return sum(self.child_scores) < self.stop_sum_score
    
    def __hash__(self) -> int:
        return hash(self.partial_solution)
    
    def __repr__(self) -> str:
        return f"DecompNode(completion={hash(self.completion)}, score={self.score})"

def dynamic_decomposition_mcts(
    problem: Problem,
    model: ChatModel | CompletionModel,
    fraction: float,
    solution_budget: int,
    stop_sum_score: float = 3.0,
    stop_if_solved: bool = False,
    split_metric: SplitMetric = SplitMetric.MEAN,  # Renamed from split_method
    uct_c: float = 0.5,
) -> DecompReturn:
    '''
    Decomposes the problem using a deviance-based, binary search approach recursively.
    If `stop_if_solved` is True, the decomposition halts as soon as a solution with score >= 1.0 is found.

    Instead of greedily selecting the best completion at each step, this function uses a Monte Carlo Tree Search (MCTS) approach to select which completion to explore next.
    '''

    decomp_return = DecompReturn(generated_solutions=[], final_decomposition=[], data_points=[])
    root_node = DecompNode(problem=problem, partial_solution="", depth=0, parent=None, score=0.0, stop_sum_score=stop_sum_score)
    tree = Tree(root_node)

    def decomp_helper(parent_node: DecompNode) -> DecompNode:
        '''
        Attempts to generate a child node for the given parent node, and adds the child node to the parent's children.
        '''
        
        decomposition = parent_node.decomposition
        intermediate_solution = "".join([step.step_str for step in decomposition])

        proposed_solution = complete_solution(
            problem=problem,
            intermediate_solution=intermediate_solution,
            model=model
        )
        decomp_return.generated_solutions.append(proposed_solution)
            
        proposed_score = proposed_solution.score if proposed_solution.score is not None else 0.0
        parent_node.child_scores.append(proposed_score)

        child_node = DecompNode(problem=parent_node.problem, depth=parent_node.depth+1, parent=parent_node, score=proposed_score, value=proposed_score, completion=proposed_solution.completion, partial_solution=proposed_solution.solution, decomposition=decomposition.copy(), stop_sum_score=stop_sum_score) # only thing we still need to change later is the child decomposition
        decomp_return.data_points.append(DecompDataPoint(completion=proposed_solution.completion, reward=proposed_score, partial_solution_steps=[step.step_str for step in decomposition], corresponding_step=intermediate_solution))
        
        # add the child node to the parent's children
        tree.add_child_node(parent_node=parent_node, child_node=child_node, action=hash(child_node.completion))

        # If the stop_sum_score is reached, we will decompose the decomposition in each child node. Only the decomposition of the best child node will be modified.
        if not parent_node.wants_children():

            for child in parent_node.action_to_node.values():
                assert isinstance(child, DecompNode)
                # 3) Calculate new metrics
                new_mean = mean(parent_node.child_scores)
                new_variance = sum((score - new_mean) ** 2 for score in parent_node.child_scores) / len(parent_node.child_scores)
                new_max_advantage = max(parent_node.child_scores) - new_mean
                new_zscore = new_max_advantage / sqrt(new_variance) if new_variance > 0 else float("inf")
                new_contribution = child.score - new_mean

                # Retrieve old metrics from the last step if it exists
                old_variance = decomposition[-1].variance if decomposition else 0.0
                old_mean = decomposition[-1].mean_score if decomposition else 1.0
                old_max_advantage = decomposition[-1].max_advantage if decomposition else 1.0
                old_zscore = old_max_advantage / sqrt(old_variance) if old_variance > 0 else float("inf")
                old_contribution = new_mean - old_mean if decomposition else -float("inf")


                # --- NEW SPLIT LOGIC DEPENDING ON 'split_metric' ---
                if split_metric == SplitMetric.VARIANCE:
                    # We mirror the original condition: if new_variance < old_variance, split the last step;
                    # otherwise, split the best next step.
                    condition = (new_variance < old_variance)
                elif split_metric == SplitMetric.MEAN:  # split_metric == "mean"
                    # If the new mean is higher than the old mean, split the last step;
                    # otherwise, split the best next step.
                    # This way we always split the step that has the lower mean score.
                    condition = (new_mean > old_mean)
                elif split_metric == SplitMetric.ADVANTAGE:
                    # If the new max advantage is higher than the old max advantage, split the last step;
                    # otherwise, split the best next step.
                    # This way we always split the step that has the lower max advantage.
                    condition = (new_max_advantage > old_max_advantage)
                elif split_metric == SplitMetric.ZSCORE:
                    # split the step the lower z-score
                    # where z-score = (max_advantage) / std = (maximum reward - mean reward) / std
                    condition = (new_zscore > old_zscore)
                elif split_metric == SplitMetric.CONTRIBUTION:
                    # split the step with the higher contribution
                    condition = (new_contribution < old_contribution)
                else:
                    raise ValueError(f"Invalid split_metric: {split_metric}")

                if condition:
                    # 4a) Try splitting the last step
                    last_step = decomposition[-1].step_str
                    next_two_steps = split_str(last_step, fraction)
                    if next_two_steps is not None:
                        next_step_1, next_step_2 = next_two_steps
                        # Overwrite the last step with the first split
                        child.decomposition[-1] = DecompStep(step_str=next_step_1, variance=old_variance, mean_score=old_mean, max_advantage=old_max_advantage)
                    else:
                        # if we cannot split the last step, we will split the best next step instead
                        condition = False

                if not condition:
                    # 4b) Split the next step
                    next_step = child.completion
                    next_two_steps = split_str(next_step, fraction)
                    if not next_two_steps:
                        # Cannot split, so just append the last solution
                        child.decomposition.append(
                            DecompStep(step_str=next_step, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage) # type: ignore
                        )
                    else:
                        next_step_1, next_step_2 = next_two_steps
                        child.decomposition.append(
                            DecompStep(step_str=next_step_1, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage) # type: ignore
                        )

        return child_node

    child_node = None
    # Start tree search
    while len(decomp_return.generated_solutions) < solution_budget:
        # Select a node to expand
        selected_node = tree.simulate_trajectory(c=uct_c)
        assert isinstance(selected_node, DecompNode)

        # Expand the selected node
        child_node = decomp_helper(selected_node)

        # Halt if solved
        if stop_if_solved and child_node.score is not None and child_node.score >= 1.0:
            break

        # Backpropagate the score
        child_node.backpropogate()

        # breakpoint()
    
    assert child_node
    decomp_return.final_decomposition = child_node.decomposition # last node in the tree is selected

    return decomp_return

def dynamic_decomposition_beam(
    problem: Problem,
    model: ChatModel | CompletionModel,
    alpha_fraction: float,
    solution_budget: int,
    stop_sum_score: float = 1.0,
    stop_if_solved: bool = False,
    split_metric: SplitMetric = SplitMetric.MEAN,  # Renamed from split_method
    beam_size: int = 2,
    beta_fraction: float = -1.0, # split amount if splitting the last step
    add_legacy: bool = False
) -> DecompReturn:
    '''
    Decomposes the problem using a deviance-based, binary search approach recursively.
    If `stop_if_solved` is True, the decomposition halts as soon as a solution with score >= 1.0 is found.

    Instead of greedily selecting the best completion at each step, this function uses beam search to select the top `beam_size` completions to explore next.
    '''
    if beta_fraction == -1.0:
        beta_fraction = alpha_fraction

    decomp_return = DecompReturn(generated_solutions=[], final_decomposition=[], data_points=[])
    root_node = DecompNode(problem=problem, partial_solution="", depth=0, parent=None, score=-float("inf"), stop_sum_score=stop_sum_score)
    tree = Tree(root_node)
    # we will also maintain a beam of size `beam_size` to keep track of the best completions
    beam: set[DecompNode] = {root_node}
    candidate_nodes: set[DecompNode] = set()

    def decomp_helper(parent_node: DecompNode) -> DecompNode:
        '''
        Attempts to generate a child node for the given parent node, and adds the child node to the parent's children.
        '''
        
        decomposition = parent_node.decomposition
        intermediate_solution = "".join([step.step_str for step in decomposition])

        proposed_solution = complete_solution(
            problem=problem,
            intermediate_solution=intermediate_solution,
            model=model
        )
        decomp_return.generated_solutions.append(proposed_solution)
            
        proposed_score = proposed_solution.score if proposed_solution.score is not None else 0.0
        parent_node.child_scores.append(proposed_score)

        child_node = DecompNode(problem=parent_node.problem, depth=parent_node.depth+1, parent=parent_node, score=proposed_score, value=proposed_score, completion=proposed_solution.completion, partial_solution=proposed_solution.solution, decomposition=decomposition.copy(), stop_sum_score=stop_sum_score) # only thing we still need to change later is the child decomposition
        decomp_return.data_points.append(DecompDataPoint(completion=proposed_solution.completion, reward=proposed_score, partial_solution_steps=[step.step_str for step in decomposition], corresponding_step=intermediate_solution))
        
        # add the child node to the parent's children
        tree.add_child_node(parent_node=parent_node, child_node=child_node, action=hash(child_node.completion))

        # If the stop_sum_score is reached, we will decompose the decomposition in each child node. Only the decomposition of the best child node will be modified.
        if not parent_node.wants_children():

            for child in parent_node.action_to_node.values():
                assert isinstance(child, DecompNode)
                # 3) Calculate new metrics
                new_mean = mean(parent_node.child_scores)
                new_variance = sum((score - new_mean) ** 2 for score in parent_node.child_scores) / len(parent_node.child_scores)
                new_max_advantage = max(parent_node.child_scores) - new_mean
                new_zscore = new_max_advantage / sqrt(new_variance) if new_variance > 0 else float("inf")
                new_contribution = child.score - new_mean

                # Retrieve old metrics from the last step if it exists
                old_variance = decomposition[-1].variance if decomposition else 0.0
                old_mean = decomposition[-1].mean_score if decomposition else 1.0
                old_max_advantage = decomposition[-1].max_advantage if decomposition else 1.0
                old_zscore = old_max_advantage / sqrt(old_variance) if old_variance > 0 else float("inf")
                old_contribution = new_mean - old_mean if decomposition else -float("inf")


                # --- NEW SPLIT LOGIC DEPENDING ON 'split_metric' ---
                if split_metric == SplitMetric.VARIANCE:
                    # We mirror the original condition: if new_variance < old_variance, split the last step;
                    # otherwise, split the best next step.
                    condition = (new_variance < old_variance)
                elif split_metric == SplitMetric.MEAN:  # split_metric == "mean"
                    # If the new mean is higher than the old mean, split the last step;
                    # otherwise, split the best next step.
                    # This way we always split the step that has the lower mean score.
                    condition = (new_mean > old_mean)
                elif split_metric == SplitMetric.ADVANTAGE:
                    # If the new max advantage is higher than the old max advantage, split the last step;
                    # otherwise, split the best next step.
                    # This way we always split the step that has the lower max advantage.
                    condition = (new_max_advantage > old_max_advantage)
                elif split_metric == SplitMetric.ZSCORE:
                    # split the step the lower z-score
                    # where z-score = (max_advantage) / std = (maximum reward - mean reward) / std
                    condition = (new_zscore > old_zscore)
                elif split_metric == SplitMetric.CONTRIBUTION:
                    # split the step with the higher contribution
                    condition = (new_contribution < old_contribution)
                else:
                    raise ValueError(f"Invalid split_metric: {split_metric}")

                if condition:
                    # 4a) Try splitting the last step
                    last_step = decomposition[-1].step_str
                    next_two_steps = split_str(last_step, beta_fraction)
                    if next_two_steps is not None:
                        next_step_1, next_step_2 = next_two_steps
                        # Overwrite the last step with the first split
                        child.decomposition[-1] = DecompStep(step_str=next_step_1, variance=old_variance, mean_score=old_mean, max_advantage=old_max_advantage)
                    else:
                        # if we cannot split the last step, we will split the best next step instead
                        condition = False

                if not condition:
                    # 4b) Split the next step
                    next_step = child.completion
                    next_two_steps = split_str(next_step, alpha_fraction)
                    if not next_two_steps:
                        # Cannot split, so just append the last solution
                        child.decomposition.append(
                            DecompStep(step_str=next_step, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage) # type: ignore
                        )
                    else:
                        next_step_1, next_step_2 = next_two_steps
                        child.decomposition.append(
                            DecompStep(step_str=next_step_1, variance=new_variance, mean_score=new_mean, max_advantage=new_max_advantage) # type: ignore
                        )

        return child_node
    
    is_solved = False
    # For each node in the beam, we will expand the node and add the children to the candidate nodes until we either reach the solution budget or the stop sum score
    while len(decomp_return.generated_solutions) < solution_budget:
        # Expand the nodes in the beam
        for node in beam:
            while len(decomp_return.generated_solutions) < solution_budget and node.wants_children():
                child_node = decomp_helper(node)
                candidate_nodes.add(child_node)
                candidate_nodes.add(node)
                # Halt if solved
                if stop_if_solved and child_node.score is not None and child_node.score >= 1.0:
                    is_solved = True
                    break

        # add beam nodes to the candidate nodes. Also increase their stop_sum_score by stop_sum_score
        if add_legacy:
            candidate_nodes.update(beam)
            for node in beam:
                node.stop_sum_score += stop_sum_score

        # breakpoint()
        
        # Select the top `beam_size` nodes from the candidate nodes
        beam = set(sorted(candidate_nodes, key=lambda x: x.score, reverse=True)[:beam_size])
        candidate_nodes = set()

        

        if is_solved:
            break

    best_node = max(beam, key=lambda x: x.score)
    decomp_return.final_decomposition = best_node.decomposition

    return decomp_return

# Example usage
if __name__ == "__main__":
    # problem_path = "data/MATH/train/algebra/4.json"
    # load the json problem
    # problem_dict = json.load(open(problem_path, "r"))
    # problem = MATHProblem(
    #     task_id='4', 
    #     problem=problem_dict["problem"], 
    #     solution=problem_dict["solution"],
    #     level=problem_dict["level"], 
    #     type=problem_dict["type"]
    # )
    print("Loading problem...")

    iter = APPSProblem.load_problems(split="train", difficulties=["competition"])
    
    problem = None
    # get second problem
    for i in range(2):
        problem = next(iter)

    print("Problem loaded.")

    model = GPT4oMini()

    print("Starting decomposition...")

    assert problem is not None
    
    # Example call with stop_if_solved=True
    decomp_return = dynamic_decomposition(
        problem=problem, 
        alpha_fraction=0.15, 
        solution_budget=30,
        stop_sum_score=1.0, 
        model=model,
        stop_if_solved=True,  # will halt decomposition as soon as a perfect solution is found
        split_metric=SplitMetric.MEAN
    )

    print(decomp_return.get_joint_solution())
    print(decomp_return.generated_solutions)
    print(decomp_return.final_decomposition)
