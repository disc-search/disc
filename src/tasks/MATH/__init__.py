from transformers import AutoTokenizer, AutoModelForCausalLM
from zmq import device
from ...headers import Problem, ChatMessage
from .math_equivalence import is_equiv
from .orm import MathORM


from dataclasses import dataclass
from datasets import load_dataset
from typing import Iterator, List
import torch

@dataclass
class MATHProblem(Problem):
    '''
    Problem for the MATH benchmark.
    https://github.com/hendrycks/math
    '''

    problem: str
    solution: str
    level: str
    subject: str
    orm: MathORM

    def get_orm_score(self, solution: str) -> float:
        '''
        Returns the ORM score for a given solution to a problem.
        '''
        return self.orm.calculate_orm_score(prompt=self.problem, answer=solution,)

    def to_dict(self) -> dict[str, str]:
        '''
        Returns a dictionary representation of the problem
        '''
        return super().to_dict() | {
            "problem": self.problem,
            "solution": self.solution,
            "level": self.level,
            "subject": self.subject,
        }

    def gen_prompt(self):  
        return f"""
Problem:
Find the domain of the expression \\( \\frac{{\\sqrt{{x-2}}}}{{\\sqrt{{5-x}}}} \\).

Solution:
The expressions inside each square root must be non-negative. Therefore, \\( x-2 \\ge 0 \\), so \\( x \\ge 2 \\), and \\( 5 - x \\ge 0 \\), so \\( x \\le 5 \\). Also, the denominator cannot be equal to zero, so \\( 5-x > 0 \\), which gives \\( x < 5 \\). Therefore, the domain of the expression is \\( \\boxed{{[2,5)}} \\).

The answer is: \\boxed{{[2,5)}}

Problem:
If \\( \\det \\mathbf{{A}} = 2 \\) and \\( \\det \\mathbf{{B}} = 12 \\), then find \\( \\det (\\mathbf{{A}} \\mathbf{{B}}). \\)

Solution:
We have that \\( \\det (\\mathbf{{A}} \\mathbf{{B}}) = (\\det \\mathbf{{A}})(\\det \\mathbf{{B}}) = (2)(12) = \\boxed{{24}}. \\)

The answer is: \\boxed{{24}}

Problem:
Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?

Solution:
If Terrell lifts two 20-pound weights 12 times, he lifts a total of \\( 2 \\cdot 12 \\cdot 20 = 480 \\) pounds of weight. If he lifts two 15-pound weights instead for \\( n \\) times, he will lift a total of \\( 2 \\cdot 15 \\cdot n = 30n \\) pounds of weight. Equating this to 480 pounds, we can solve for \\( n \\):
\\[
30n = 480 \\\\
\\Rightarrow \\qquad n = \\frac{{480}}{{30}} = \\boxed{{16}}
\\]

The answer is: \\boxed{{16}}

Problem:
If the system of equations
\\[
6x - 4y = a, \\\\
6y - 9x = b
\\]
has a solution \\( (x, y) \\) where \\( x \\) and \\( y \\) are both nonzero, find \\( \\frac{{a}}{{b}} \\), assuming \\( b \\) is nonzero.

Solution:
If we multiply the first equation by \\( -\\frac{{3}}{{2}} \\), we obtain \\( 6y - 9x = -\\frac{{3}}{{2}}a \\). Since we also know that \\( 6y - 9x = b \\), we have \\( -\\frac{{3}}{{2}}a = b \\Rightarrow \\frac{{a}}{{b}} = \\boxed{{-\\frac{{2}}{{3}}}}. \\)

The answer is: \\boxed{{-\\frac{{2}}{{3}}}}

Problem:
{self.problem}

Solution:
"""

    def extract_answer(self, output: str) -> str:
        '''
        Parse out the text in the first '\\boxed{...}' in the output string.
        '''
        start = output.find("\\boxed{") + len("\\boxed{")
        end = output.find("}", start)
        return output[start:end]
    
    def parse_output(self, output: str) -> str:
        '''
        Trim the output string to remove anything after the first '\\boxed{...}', inclusive.
        '''
        start = output.find("\\boxed{")
        end = output.find("}", start) + 1
        return output[:end]
    
    def evaluate(self, solution: str) -> float:
        '''
        Returns the reward for a given solution to a problem.

        First we check if the proposed answer is equivalent to the correct answer.

        If not we use an ORM to give an approximate score.
        '''
        proposed_answer = self.extract_answer(solution)
        correct_answer = self.extract_answer(self.solution)
        if is_equiv(proposed_answer, correct_answer, verbose=False):
            return 1.0
        else:
            score = self.get_orm_score(proposed_answer)
            if score >= 1.0: # score should never be greater than 1.0
                raise ValueError(f"ORM score {score} should never be greater than 1.0")
                score = 0.99
                
            return score
    
    @staticmethod
    def load_problems(split:str="test", subset: str="full", orm_model_name: str = "RLHFlow/Llama3.1-8B-ORM-Deepseek-Data") -> list['Problem'] | Iterator['Problem']: # type: ignore
        '''
        Loads problems from the hub (like Hugging Face) and returns an iterator over them.
        '''
        orm = MathORM(orm_model_name)

        if subset == "full":
            dataset = load_dataset("hendrycks/competition_math", split=split)

            for i, problem in enumerate(dataset):
                # Parse problem fields
                yield MATHProblem(problem=problem["problem"], solution=problem["solution"], level=problem["level"], subject=problem["type"], task_id=str(i), orm=orm)
        elif subset == "math500":
            dataset = load_dataset("HuggingFaceH4/MATH-500", split=split)

            for i, problem in enumerate(dataset):
                # Parse problem fields
                yield MATHProblem(problem=problem["problem"], solution=problem["solution"], level=problem["level"], subject=problem["subject"], task_id=problem["unique_id"], orm=orm)
        else:
            raise ValueError(f"Invalid subset: {subset}")

    
    def gen_chat_prompt(self) -> List[ChatMessage]:
        """
        Prompt the LLM to generate a solution to the problem in chat format.
        Returns a list of ChatMessage objects.
        """
        # 1) System message to give high-level instructions about how the model should respond
        system_message = ChatMessage(
            role="system",
            content=(
                "You are a helpful math tutor. Provide detailed step-by-step reasoning for each problem, "
                "and then give the final concise answer in LaTeX form inside \\(\\boxed{...}\\)."
            )
        )

        # 2) Build the user prompt content using the same examples as in gen_prompt, plus the final problem
        user_content = f"""
Problem:
Find the domain of the expression \\( \\frac{{\\sqrt{{x-2}}}}{{\\sqrt{{5-x}}}} \\).

Solution:
The expressions inside each square root must be non-negative. Therefore, \\( x-2 \\ge 0 \\), so \\( x \\ge 2 \\), and \\( 5 - x \\ge 0 \\), so \\( x \\le 5 \\). Also, the denominator cannot be equal to zero, so \\( 5-x > 0 \\), which gives \\( x < 5 \\). Therefore, the domain of the expression is \\( \\boxed{{[2,5)}} \\).

The answer is: \\boxed{{[2,5)}}

Problem:
If \\( \\det \\mathbf{{A}} = 2 \\) and \\( \\det \\mathbf{{B}} = 12 \\), then find \\( \\det (\\mathbf{{A}} \\mathbf{{B}}). \\)

Solution:
We have that \\( \\det (\\mathbf{{A}} \\mathbf{{B}}) = (\\det \\mathbf{{A}})(\\det \\mathbf{{B}}) = (2)(12) = \\boxed{{24}}. \\)

The answer is: \\boxed{{24}}

Problem:
Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?

Solution:
If Terrell lifts two 20-pound weights 12 times, he lifts a total of \\( 2 \\cdot 12 \\cdot 20 = 480 \\) pounds of weight. If he lifts two 15-pound weights instead for \\( n \\) times, he will lift a total of \\( 2 \\cdot 15 \\cdot n = 30n \\) pounds of weight. Equating this to 480 pounds, we can solve for \\( n \\):
\\[
30n = 480 \\\\
\\Rightarrow \\quad n = \\frac{{480}}{{30}} = \\boxed{{16}}
\\]

The answer is: \\boxed{{16}}

Problem:
If the system of equations
\\[
6x - 4y = a, \\\\
6y - 9x = b
\\]
has a solution \\( (x, y) \\) where \\( x \\) and \\( y \\) are both nonzero, find \\( \\frac{{a}}{{b}} \\), assuming \\( b \\) is nonzero.

Solution:
If we multiply the first equation by \\( -\\frac{{3}}{{2}} \\), we obtain \\( 6y - 9x = -\\frac{{3}}{{2}}a \\). Since we also know that \\( 6y - 9x = b \\), we have \\( -\\frac{{3}}{{2}}a = b \\Rightarrow \\frac{{a}}{{b}} = \\boxed{{-\\frac{{2}}{{3}}}}. \\)

The answer is: \\boxed{{-\\frac{{2}}{{3}}}}

Problem:
{self.problem}

Solution:
"""

        user_message = ChatMessage(role="user", content=user_content)

        # Return the list of messages in the chat sequence
        return [system_message, user_message]