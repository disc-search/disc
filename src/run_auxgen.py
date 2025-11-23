import hydra
from omegaconf import DictConfig, OmegaConf
from src.testgen_manager import TestGenManager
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

@hydra.main(config_path='conf', config_name='auxgen', version_base='1.2', )
def main(cfg: DictConfig) -> None:
    logging.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    auxgen_path = get_real_path(cfg.paths.auxgen_path)
    logging.info(f"Aux generation path: {auxgen_path}")
    # Ensure the test generation directory exists
    os.makedirs(os.path.dirname(auxgen_path), exist_ok=True)

    original_report_card_path = get_real_path(cfg.paths.report_card_path)
    logging.info(f"Original report card path: {original_report_card_path}")
    # Ensure the report card directory exists
    os.makedirs(os.path.dirname(original_report_card_path), exist_ok=True)

    model = cfg.model
    temperature = cfg.temperature

    # Dynamic import of the Problem class
    problem_class = import_class(cfg.task.class_module, cfg.task.class_name)
    assert issubclass(problem_class, Problem)
    logging.info(f"Problem class: {problem_class}")
    
    # Load the problem set
    problem_set = problem_class.load_problems(**cfg.task.params)

    # Initialize the CodingProblemManager with paths from the configuration
    manager = TestGenManager(
        problems=problem_set,
        test_gen_path=auxgen_path,
        report_card_path=original_report_card_path,
        model=model,
        temperature=temperature,
    )

    manager.append_to_report_card(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    max_problems = cfg.max_problems
    top_k_problems = cfg.top_k_problems

    # Example operation: solve unsolved problems
    manager.solve_unsolved_problems(max_problems=max_problems, top_k_problems=top_k_problems)

if __name__ == "__main__":
    main()