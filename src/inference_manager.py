from .utils import AbstractLogged
from .headers import Solver, Problem

import json
import os
from typing import Optional, Iterator
from dataclasses import dataclass, asdict


class InferenceExperimentManager(AbstractLogged):
    '''
    Coding problem environment that sets up our experiment
    '''


    def __init__(self, problems: Iterator[Problem] | list[Problem], solver: Solver, solution_set_path: str, report_card_path: str, results_path: str, copy_solution_set_path: Optional[str] = None) -> None:
        '''
        Args:
            problems: Problems to solve
            solver: Solver that will be used to solve the problems
            solution_set_path: Path to the solution set, usually a jsonl file
            report_card_path: Path to the report card
            results_path: Path to store other results
        '''
        super().__init__()
        self.solver = solver
        self.problems = problems
        self.solution_set_path = solution_set_path
        self.report_card_path = report_card_path
        self.results_path = results_path
        self.solved_task_ids = self.load_solved_task_ids(solution_set_path)
        if copy_solution_set_path is not None: # copy the solved solutions over
            self.copy_solved_solutions(source_path=copy_solution_set_path, dest_path=solution_set_path, solved_task_ids=self.solved_task_ids)
            self.solved_task_ids = self.load_solved_task_ids(solution_set_path)

    @staticmethod
    def load_jsonl_file(filepath: str) -> list:
        data = []
        if os.path.exists(filepath):
            with open(filepath, 'r') as file:
                for line in file:
                    data.append(json.loads(line))
        return data

    @staticmethod
    def append_to_jsonl_file(entry: dict, filepath: str) -> None:
        with open(filepath, 'a') as file:
            file.write(json.dumps(entry) + '\n')

    @staticmethod
    def copy_solved_solutions(source_path: str, dest_path: str, solved_task_ids: set) -> None:
        '''
        Append the solved solutions from one file to another that are not already in the destination file (i.e. task id is not already there) and have 'is_solved' set to True
        '''
        with open(source_path, 'r') as source_file:
            with open(dest_path, 'a') as dest_file:
                for line in source_file:
                    solution_dict = json.loads(line)
                    if solution_dict['task_id'] not in solved_task_ids and solution_dict['is_solved']:
                        dest_file.write(line)


    def load_solved_task_ids(self, solution_set_path: str) -> set:
        task_ids = set()
        if os.path.exists(solution_set_path):
            with open(solution_set_path, 'r') as file:
                for line in file:
                    solution_dict = json.loads(line)
                    task_ids.add(solution_dict['task_id'])
        return task_ids

    def solve_unsolved_problems(self, pass_at_k: int = 1, max_problems: int = -1, top_k_problems: int = -1) -> None:
        '''
        Solve any problems that have not yet been solved

        Args:
            pass_at_k: The number of completions to generate before passing the problem
            max_problems: The maximum number of problems to solve. If -1, solve all problems
            top_k_problems: The number of problems from the top of the problems list to solve. If -1, solve all problems
        '''
        num_solved = 0
        for i, problem in enumerate(self.problems):
            if top_k_problems != -1 and i >= top_k_problems:
                break

            if problem.task_id not in self.solved_task_ids:
                solver_return = self.solver.solve(problem)
                score = problem.evaluate(solver_return.best_answer)
                self.solved_task_ids.add(problem.task_id)
                is_solved = score == 1.0

                save_dict = problem.to_dict() | asdict(solver_return)
                save_dict['is_solved'] = is_solved

                self.append_to_jsonl_file(save_dict, self.solution_set_path)
                self.logger.info("Solved problem %s", problem.task_id)
                num_solved += 1
                # breakpoint()
                if num_solved == max_problems:
                    break

        # self.log_solution_stats()
        
    def append_to_report_card(self, entry: str) -> None:
        '''
        Append an entry to the report card
        '''
        with open(self.report_card_path, 'a') as file:
            file.write(entry + '\n')

    def log_solution_stats(self) -> None:
        '''
        We log stats such as the proportion of problems solved and the confusion matrix
        '''
        solved_problems = 0
        total_problems = 0
        true_positive = 0
        true_negative = 0
        false_positive = 0
        false_negative = 0
        first_generation = 0
        pass_on_first_try = 0
        solved_not_on_first_try = 0
        solved_first_generation = 0
        solved_secondplus_generation = 0
        sum_similarity = 0

        with open(self.solution_set_path, 'r') as file:
            for line in file:
                solution_dict = json.loads(line)
                total_problems += 1
                if solution_dict['is_solved']:
                    solved_problems += 1
                    if 'pass_on_first_try' in solution_dict:
                        if not solution_dict['pass_on_first_try']:
                            solved_not_on_first_try += 1

                if solution_dict['generation'] == 0:
                    first_generation += 1
                    if solution_dict['is_solved']:
                        solved_first_generation += 1
                else:
                    if solution_dict['is_solved']:
                        solved_secondplus_generation += 1

                if 'pass_on_first_try' in solution_dict:
                    if solution_dict['pass_on_first_try']:
                        pass_on_first_try += 1

                if 'avg_similarity' in solution_dict['extra_kwargs']:
                    sum_similarity += solution_dict['extra_kwargs']['avg_similarity']
                    

        proportion_solved = solved_problems / total_problems if total_problems > 0 else 0
        self.append_to_report_card(f"Proportion of problems solved: {proportion_solved}")
        self.append_to_report_card("Confusion matrix:")
        self.append_to_report_card(f"True positive: {true_positive}")
        self.append_to_report_card(f"True negative: {true_negative}")
        self.append_to_report_card(f"False positive: {false_positive}")
        self.append_to_report_card(f"False negative: {false_negative}")

        
        self.append_to_report_card(f"Proportion of solutions that do not pass validation tests: {(true_negative + false_negative) / total_problems}")
        self.append_to_report_card(f"Proportion of passing on first try: {pass_on_first_try / total_problems}")
        # self.append_to_report_card(f"Proportion of solved given passing on first try: {pass_on_first_try / (true_positive + false_positive)}")
        self.append_to_report_card(f"Proportion of passing not on first try: {1.0 - pass_on_first_try / total_problems - (true_negative + false_negative) / total_problems}")
        self.append_to_report_card(f"Proportion of solved not on first try: {solved_not_on_first_try/total_problems}")
        self.append_to_report_card(f"Proportion of using 1st generation solution as submitted solution: {first_generation / total_problems}")
        self.append_to_report_card(f"Proportion of solved using 1st generation solution as submitted solution: {solved_first_generation / total_problems}")
        self.append_to_report_card(f"Proportion of solved using 2nd+ generation solution as submitted solution: {solved_secondplus_generation / total_problems}")
        self.append_to_report_card(f"Average similarity of solutions: {sum_similarity / total_problems}")