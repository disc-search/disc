from .utils import AbstractLogged
from .headers import ChatModel, Solver, Problem
from .llm_models import STRING_TO_MODEL

import json
import os
from typing import Optional, Iterator
from dataclasses import dataclass, asdict


class TestGenManager(AbstractLogged):
    '''
    Generates test cases for each problem in the problem set
    '''

    model: ChatModel

    def __init__(self, problems: Iterator[Problem] | list[Problem], test_gen_path: str, report_card_path: str, model: ChatModel | str, temperature: float = 0.0) -> None:
        '''
        Args:
            problems: Problems to solve
            solver: Solver that will be used to solve the problems
            solution_set_path: Path to the solution set, usually a jsonl file
            report_card_path: Path to the report card
            results_path: Path to store other results
        '''
        super().__init__()
        self.problems = problems
        self.test_gen_path = test_gen_path
        self.report_card_path = report_card_path
        self.solved_task_ids = self.load_solved_task_ids(test_gen_path)
        if isinstance(model, str):
            model = STRING_TO_MODEL[model]()
        assert isinstance(model, ChatModel)
        self.model = model
        self.temperature = temperature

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
                # Generate auxiliary information
                aux_dict = self.generate_aux(problem)
                self.solved_task_ids.add(problem.task_id)
                save_dict = problem.to_dict() | aux_dict

                self.append_to_jsonl_file(save_dict, self.test_gen_path)
                self.logger.info("Solved problem %s", problem.task_id)
                num_solved += 1
                if num_solved == max_problems:
                    break

        
    def append_to_report_card(self, entry: str) -> None:
        '''
        Append an entry to the report card
        '''
        with open(self.report_card_path, 'a') as file:
            file.write(entry + '\n')

    def generate_aux(self, problem: Problem) -> dict:
        '''
        Generates a dictionary containing auxiliary information such as test cases and expected outputs for a given problem.
        Tries up to 6 iterations to generate and parse outputs until successful.
        '''
        prompt_messages = problem.gen_aux_chat_prompt()

        for attempt in range(6):
            try:
                completions = self.model.chat(messages=prompt_messages, num_comps=1, temperature=self.temperature)
                # breakpoint()
                proposed_dictionary = problem.parse_aux_output(completions[0].content)
                # breakpoint()
                return proposed_dictionary
            except Exception as e:
                self.logger.info(f"Attempt {attempt + 1} failed: {e}")

        # If all attempts fail, raise the last exception
        raise RuntimeError("Failed to generate and parse auxiliary information after 6 attempts.")


        
