
from ..headers import Solver, CompletionModel, ChatModelAsCompletionModel, ChatModel, Problem, SolverReturn
from ..llm_models import STRING_TO_MODEL

from typing import Any, Optional
import numpy as np
import numpy as np
import time
import tracemalloc
import psutil
import os

class BaseSolver(Solver):
    '''
    Base solver with shared resource tracking (runtime, memory, tokens, etc).
    '''

    model: CompletionModel

    def __init__(self, model: CompletionModel | str, temperature: float, rng: np.random.Generator = np.random.default_rng(42)):
        if isinstance(model, str):
            model = STRING_TO_MODEL[model]()
            if isinstance(model, ChatModel):
                model = ChatModelAsCompletionModel(model)
        assert isinstance(model, CompletionModel)
        super().__init__()
        self.model = model
        self.temperature = temperature
        self.rng = rng

    def solve(self, problem: Problem) -> SolverReturn:
        '''
        Wraps _solve() with runtime, memory, and token usage tracking.
        '''
        self.model.reset_stats()

        # Track runtime
        start_time = time.perf_counter()

        # Track resident memory
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss

        # Track peak memory
        tracemalloc.start()

        # Call subclass-defined logic
        result: SolverReturn = self._solve(problem)

        # Finish tracking
        end_time = time.perf_counter()
        runtime_sec = end_time - start_time

        mem_after = process.memory_info().rss
        resident_mem_mb = (mem_after - mem_before) / (1024 ** 2)

        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = peak_mem / (1024 ** 2)

        # Fill in tracking data
        result.total_runtime = runtime_sec
        result.resident_memory_usage = resident_mem_mb
        result.peak_memory_usage = peak_mem_mb
        result.total_tokens = self.model.total_tokens
        result.output_tokens = self.model.output_tokens
        result.total_requests = self.model.total_requests
        result.model_runtime = self.model.total_runtime

        return result

    def _solve(self, problem: Problem) -> SolverReturn:
        raise NotImplementedError("Subclasses must implement _solve()")
