import hydra
from omegaconf import DictConfig, OmegaConf
from src.inference_manager import InferenceExperimentManager
from importlib import import_module
import importlib
import os
import logging
from .headers import Problem, Solver

original_cwd = os.getcwd()

def get_real_path(path: str) -> str:
    '''
    Gets the real, non-hydra modified path using the original cwd
    '''
    return os.path.join(original_cwd, path)

def import_class(relative_module_path: str, class_name: str):
    try:
        module = importlib.import_module(relative_module_path)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        raise ImportError(f"Error importing {class_name} from {relative_module_path}: {str(e)}")

@hydra.main(config_path='conf', config_name='inference', version_base='1.2', )
def main(cfg: DictConfig) -> None:
    logging.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    original_solution_set_path = get_real_path(cfg.paths.solution_set_path)
    logging.info(f"Original solution set path: {original_solution_set_path}")
    # Ensure the solution directory exists
    os.makedirs(os.path.dirname(original_solution_set_path), exist_ok=True)

    original_report_card_path = get_real_path(cfg.paths.report_card_path)
    logging.info(f"Original report card path: {original_report_card_path}")
    # Ensure the report card directory exists
    os.makedirs(os.path.dirname(original_report_card_path), exist_ok=True)

    original_results_path = get_real_path(cfg.paths.results_path)
    logging.info(f"Original results path: {original_results_path}")
    # Ensure the report card directory exists
    os.makedirs(os.path.dirname(original_results_path), exist_ok=True)

    original_copy_solution_set_path = get_real_path(cfg.paths.copy_solution_set_path) if cfg.paths.copy_solution_set_path is not None else None
    logging.info(f"Original copy solution set path: {original_copy_solution_set_path}")

    # Dynamic import of the Problem class
    problem_class = import_class(cfg.task.class_module, cfg.task.class_name)
    assert issubclass(problem_class, Problem)
    
    # Load the problem set
    problem_set = problem_class.load_problems(**cfg.task.params)
    # print how many problems are in the problem set
    num_problems = sum(1 for _ in problem_set)
    logging.info(f"Number of problems in the problem set: {num_problems}")
    # load the problem set again
    problem_set = problem_class.load_problems(**cfg.task.params)

    # Dynamic import of the solver class
    solver = import_class(cfg.solver.class_module, cfg.solver.class_name)(**cfg.solver.params)
    assert isinstance(solver, Solver)

    # Initialize the CodingProblemManager with paths from the configuration
    manager = InferenceExperimentManager(
        problems=problem_set,
        solver=solver,
        solution_set_path=original_solution_set_path,
        report_card_path=original_report_card_path,
        results_path=original_results_path,
        copy_solution_set_path=original_copy_solution_set_path,
    )

    manager.append_to_report_card(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    max_problems = cfg.max_problems
    top_k_problems = cfg.top_k_problems

    # Example operation: solve unsolved problems
    manager.solve_unsolved_problems(max_problems=max_problems, top_k_problems=top_k_problems)

if __name__ == "__main__":
    main()