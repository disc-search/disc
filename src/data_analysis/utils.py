import json

from collections import defaultdict
from typing import Hashable, Optional

import numpy as np
from numpy import average

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Wedge

from scipy.interpolate import make_interp_spline
from scipy.stats import norm, t


def calculate_similarity_metrics(answers: list[str]) -> dict:
    return {}


def log_solution_stats(solutions_path: str, csv_path: Optional[str] = None, csv_index: Optional[str] = None, max_problems: Optional[int] = None, display: bool = False) -> dict:
    '''
    We log stats such as the proportion of problems solved and the confusion matrix
    '''
    stats_dict: dict = {"csv_index": csv_index}

    solved_problems = 0
    total_problems = 0

    sum_output_tokens = 0
    sum_total_tokens = 0
    sum_requests = 0
    model_to_total_runtime_ratios = []

    solved_index_frequency = defaultdict(int)
    solved_output_token_frequency = defaultdict(int)
    solved_total_token_frequency = defaultdict(int)
    solved_request_frequency = defaultdict(int)
    solved_runtime_frequency = defaultdict(int)
    
    sum_number_generated_answers = 0
    # we will also log the similarity metrics
    sim_metrics = defaultdict(float)

    # for decomposition based methods
    actual_partition_steps = []
    total_partition_steps = []
    all_rewards = [] # list of every reward ever generated

    # we will also log the average number of samples generated per step, average mean reward per step, and average std reward per step
    samples_per_step = []
    mean_reward_per_step = []
    std_reward_per_step = []

    # the next few stats will be ordered by the step index
    step_index_to_num_samples = defaultdict(list[int])
    step_index_to_mean_reward = defaultdict(list[float])
    step_index_to_std_reward = defaultdict(list[float])

    step_index_all_stats: dict[str, list] = defaultdict(list[float]) # dictionary stats with keys such as step_index, num_samples, mean_reward, std_reward

    # we will also calculate the average variance of the mean reward across steps and the average variance of the std reward across step
    # the variance is averaged across all problems
    variance_samples_per_step = []
    variance_mean_reward_per_steps = [] # ideally variance should be low
    variance_std_reward_per_steps = []


    with open(solutions_path, 'r') as file:
        for line in file:
            if max_problems is not None and total_problems >= max_problems:
                break

            solution_dict = json.loads(line)
            
            if solution_dict['is_solved']:
                solved_problems += 1

                if 'output_tokens' in solution_dict:
                        solved_output_token_frequency[solution_dict['output_tokens']] += 1

                if 'total_tokens' in solution_dict:
                    solved_total_token_frequency[solution_dict['total_tokens']] += 1

                if 'total_requests' in solution_dict:
                    solved_request_frequency[solution_dict['total_requests']] += 1

                if 'total_runtime' in solution_dict:
                    solved_runtime_frequency[solution_dict['total_runtime']] += 1

            if 'total_runtime' in solution_dict and 'model_runtime' in solution_dict:
                total_runtime = solution_dict['total_runtime']
                model_runtime = solution_dict['model_runtime']
                model_to_total_runtime_ratios.append(model_runtime / total_runtime)

            if 'generated_answers' in solution_dict:
                generated_answers = solution_dict['generated_answers']
                # add the similarity metrics to the sim_metrics dictionary
                new_metrics = calculate_similarity_metrics(generated_answers)
                for key, value in new_metrics.items():
                    sim_metrics[key] += value

                if solution_dict['is_solved']:
                    solved_index_frequency[len(generated_answers)] += 1

                sum_number_generated_answers += len(generated_answers)

            if 'output_tokens' in solution_dict:
                sum_output_tokens += solution_dict['output_tokens']

            if 'total_tokens' in solution_dict:
                sum_total_tokens += solution_dict['total_tokens']

            if 'total_requests' in solution_dict:
                sum_requests += solution_dict['total_requests']


            # for decomposition based methods 
            if 'final_partition' in solution_dict:
                actual_partition_steps.append(len(solution_dict['final_partition']))
            
            if 'total_partition_steps' in solution_dict:
                total_partition_steps.append(solution_dict['total_partition_steps'])

            if 'data_points' in solution_dict:
                step_to_rewards = defaultdict(list)
                for point in solution_dict['data_points']:
                    partial_solution = "".join(point['partial_solution_steps'])
                    step_to_rewards[partial_solution].append(point['reward'])

                num_samples_per_step = []
                mean_reward_per_step = []
                std_reward_per_step = []
                for i, (step, rewards) in enumerate(step_to_rewards.items()):
                    num_samples_per_step.append(len(rewards))
                    mean_reward_per_step.append(average(rewards))
                    std_reward_per_step.append(np.std(rewards))

                    step_index_to_num_samples[i+1].append(len(rewards))
                    step_index_to_mean_reward[i+1].append(float(average(rewards)))
                    step_index_to_std_reward[i+1].append(float(np.std(rewards)))

                    for reward in rewards:
                        all_rewards.append(reward)

                    # step_index_all_stats['step_index'].append(i+1)
                    # step_index_all_stats['num_samples'].append(len(rewards))
                    # step_index_all_stats['mean_reward'].append(float(average(rewards)))
                    # step_index_all_stats['std_reward'].append(float(np.std(rewards)))
                    

                if len(step_to_rewards) > 0:
                    samples_per_step.append(average(num_samples_per_step))
                    mean_reward_per_step.append(average(mean_reward_per_step))
                    std_reward_per_step.append(average(std_reward_per_step))

                    # calculate the variance of the number of samples per step, the variance of the mean reward per step, and the variance of the std reward per step
                    variance_samples_per_step.append(np.var(num_samples_per_step))
                    variance_mean_reward_per_steps.append(np.var(mean_reward_per_step))
                    variance_std_reward_per_steps.append(np.var(std_reward_per_step))



            total_problems += 1


    solved_index_frequency = {k: v / total_problems for k, v in solved_index_frequency.items()}

    solved_output_token_frequency = {k: v / total_problems for k, v in solved_output_token_frequency.items()}

    solved_request_frequency = {k: v / total_problems for k, v in solved_request_frequency.items()}

    actual_partition_step_frequency = defaultdict(int)
    total_partition_step_frequency = defaultdict(int)
    for step in actual_partition_steps:
        actual_partition_step_frequency[step] += 1

    for step in total_partition_steps:
        total_partition_step_frequency[step] += 1

    actual_partition_step_frequency = {k: v / len(actual_partition_steps) for k, v in actual_partition_step_frequency.items()}
    total_partition_step_frequency = {k: v / len(total_partition_steps) for k, v in total_partition_step_frequency.items()}

    # for stats ordered by step index, take average across each step index
    sum_of_sum_samples = sum([sum(v) for v in step_index_to_num_samples.values()])
    step_num_sample_frequency = {k: sum(v)/sum_of_sum_samples for k, v in step_index_to_num_samples.items()}
    step_to_average_num_samples = {k: float(average(v)) for k, v in step_index_to_num_samples.items()}
    step_to_average_mean_reward = {k: float(average(v)) for k, v in step_index_to_mean_reward.items()}
    step_to_average_std_reward = {k: float(average(v)) for k, v in step_index_to_std_reward.items()}

    
    
    print(f"Number of problems: {total_problems}")

    stats_dict['num_problems'] = total_problems
    stats_dict['num_partitioned_problems'] = len(actual_partition_steps)
    stats_dict['solved_proportion'] = solved_problems / total_problems
    stats_dict['average_output_tokens'] = sum_output_tokens / total_problems
    stats_dict['average_total_tokens'] = sum_total_tokens / total_problems
    stats_dict['average_total_requests'] = sum_requests / total_problems
    stats_dict['average_number_generated_answers'] = sum_number_generated_answers / total_problems
    stats_dict['solved_index_frequency'] = solved_index_frequency
    stats_dict['solved_output_token_frequency'] = solved_output_token_frequency
    stats_dict['solved_request_frequency'] = solved_request_frequency
    stats_dict['solved_runtime_frequency'] = solved_runtime_frequency
    stats_dict['model_to_total_runtime_ratios'] = model_to_total_runtime_ratios
    stats_dict['model_to_total_runtime_ratio'] = average(model_to_total_runtime_ratios)


    # for decomposition based methods only
    stats_dict['average_actual_partition_steps'] = average(actual_partition_steps)
    stats_dict['average_total_partition_steps'] = average(total_partition_steps)
    stats_dict['average_samples_per_step'] = average(samples_per_step)
    stats_dict['average_mean_reward_per_step'] = average(mean_reward_per_step)
    stats_dict['average_std_reward_per_step'] = average(std_reward_per_step)
    stats_dict['average_variance_samples_per_step'] = average(variance_samples_per_step)
    stats_dict['average_variance_mean_reward_per_steps'] = average(variance_mean_reward_per_steps)
    stats_dict['average_variance_std_reward_per_steps'] = average(variance_std_reward_per_steps)
    stats_dict['actual_partition_step_frequency'] = actual_partition_step_frequency
    stats_dict['total_partition_step_frequency'] = total_partition_step_frequency
    stats_dict['all_rewards'] = all_rewards
    stats_dict['step_to_average_num_samples'] = step_to_average_num_samples
    stats_dict['step_to_average_mean_reward'] = step_to_average_mean_reward
    stats_dict['step_to_average_std_reward'] = step_to_average_std_reward
    stats_dict['step_num_sample_frequency'] = step_num_sample_frequency
    stats_dict['step_index_all_stats'] = step_index_all_stats
    
    if display:
        for key, value in stats_dict.items():
            print(f"{key}: {value}")

        # now print the dictionary values out as a semi-colon separated string
        print(";".join([str(value) for value in stats_dict.values()]))

    if csv_path is None or csv_index is None:
        return stats_dict
        # return ";".join([str(value) for value in stats_dict.values()])
    # load the csv file. If the csv_index is not in the file, add the stats_dict values to the file. Otherwise, update the values
    with open(csv_path, 'r') as file:
        lines = file.readlines()
        for i, line in enumerate(lines):
            if line.startswith(csv_index):
                lines[i] = ";".join([str(value) for value in stats_dict.values()]) + "\n"
                break
        else:
            lines.append(";".join([str(value) for value in stats_dict.values()]) + "\n")

    with open(csv_path, 'w') as file:
        file.writelines(lines)

    # return ";".join([str(value) for value in stats_dict.values()])
    return stats_dict

def filter_by_task_id(input_jsonl_path, output_jsonl_path, task_ids):
    """
    Filters entries in a JSONL file by task_id and saves them to a JSONL file.

    Args:
        input_jsonl_path (str): Path to the input .jsonl file.
        output_jsonl_path (str): Path to the output .jsonl file.
        task_ids (list): List of task_id values to keep.
    """
    with open(input_jsonl_path, 'r') as infile, open(output_jsonl_path, 'w') as outfile:
        for line in infile:
            if line.strip():
                item = json.loads(line)
                if item.get("task_id") in task_ids:
                    outfile.write(json.dumps(item) + '\n')


def extract_first_n_task_ids(jsonl_path, n=100):
    """
    Extracts the first N unique task_ids from a JSONL file in order of appearance.

    Args:
        jsonl_path (str): Path to the input .jsonl file.
        n (int): Number of task_ids to extract.

    Returns:
        List of first N unique task_ids.
    """
    seen = set()
    ordered_task_ids = []

    with open(jsonl_path, 'r') as infile:
        for line in infile:
            if line.strip():
                item = json.loads(line)
                task_id = item.get("task_id")
                if task_id and task_id not in seen:
                    seen.add(task_id)
                    ordered_task_ids.append(task_id)
                    if len(ordered_task_ids) >= n:
                        break

    return ordered_task_ids


# Defining the function to produce the figure
def create_index_graph(
    data: dict[str, dict[int, float]], 
    title: str = "Scaling curves", 
    ordered_data: Optional[list[str]] = None,
    save_as: Optional[str] = "pdf",  # Optional file format to save the figure
    max_x: Optional[int] = None      # Optional maximum x value to display on the x-axis
) -> None:

    if ordered_data is None:
        ordered_data = data.keys()
    
    # Prepare the labels, ensuring we ignore None values in keys
    labels_new = sorted(set(key for dist in data.values() for key in dist.keys() if key is not None))

    # Filter labels based on max_x if provided
    if max_x is not None:
        labels_new = [label for label in labels_new if label <= max_x]
    
    # Prepare cumulative data
    cumulative_data_new = {key: [0] * len(labels_new) for key in data}
    for name, dist in data.items():
        cumulative_sum = 0
        for i, label in enumerate(labels_new):
            cumulative_sum += dist.get(label, 0)
            cumulative_data_new[name][i] = cumulative_sum

    # Set color scale (starting from a darker spectrum of Viridis)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(ordered_data)))

    # Plotting
    plt.figure(figsize=(5, 3), dpi=300)  # High DPI for better resolution
    for i, name in enumerate(ordered_data):
        plt.plot(labels_new, cumulative_data_new[name], marker='o', label=name, color=colors[i])

    # Add title, labels, and grid
    plt.title(title, fontsize=14)
    plt.xlabel("Number of solutions generated (k)")
    plt.ylabel("Proportion correct (Pass@k)")
    plt.grid(True)
    plt.legend()

    # Save as vector-based format if specified
    if save_as:
        plt.savefig(f"passk_scaling.{save_as}", format=save_as, bbox_inches="tight")
        print(f"Figure saved as scaling_curves.{save_as}")
    else:
        # Show the figure
        plt.show()
    

# Example usage of the function with the previous data
new_data = {
    
    "Ours": {0: 0.66875, 1: 0.09375, 7: 0.0125, None: 0.10625, 3: 0.03125, 2: 0.03125, 5: 0.025, 4: 0.01875, 6: 0.0125},
    "Line": {0: 0.70625, 1: 0.0625, None: 0.16875, 4: 0.0125, 3: 0.0125, 9: 0.00625, 5: 0.00625, 6: 0.0125, 7: 0.00625, 8: 0.00625},
    "Tree": {0: 0.71875, None: 0.24375, 1: 0.03125, 3: 0.00625},
    "BoN": {0: 0.7125, None: 0.24375, 1: 0.01875, 8: 0.00625, 3: 0.0125, 7: 0.00625},
    
}

# Defining the function to produce the figure
def create_token_graph(
    data: dict[str, dict[int, float]], 
    title: str = "Scaling curves", 
    ordered_data: Optional[list[str]] = None,
    save_as: Optional[str] = "pdf",  # Optional file format to save the figure
    max_token: Optional[int] = None,  # Maximum value for the x-axis
    min_token: Optional[int] = None,  # Minimum value for the x-axis
    log_scale: bool = False  # Option to use log scale for the x-axis
) -> None:

    if ordered_data is None:
        ordered_data = data.keys()
    
    # Prepare the labels, ensuring we ignore None values in keys
    labels_new = sorted(set(key for dist in data.values() for key in dist.keys() if key is not None))
    
    # Prepare cumulative data for all labels
    cumulative_data_new = {key: [0] * len(labels_new) for key in data}
    for name, dist in data.items():
        cumulative_sum = 0
        for i, label in enumerate(labels_new):
            cumulative_sum += dist.get(label, 0)
            cumulative_data_new[name][i] = cumulative_sum
    
    # Filter labels and corresponding cumulative sums for plotting
    filtered_labels = [label for label in labels_new if (min_token is None or label >= min_token)]
    if max_token is not None:
        filtered_labels = [label for label in filtered_labels if label <= max_token]
        
    filtered_cumulative_data = {
        key: [cumulative_data_new[key][i] for i, label in enumerate(labels_new) 
              if (min_token is None or label >= min_token) and (max_token is None or label <= max_token)]
        for key in cumulative_data_new
    }

    # Set color scale (starting from a darker spectrum of Viridis)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(ordered_data)))

    # Plotting
    plt.figure(figsize=(5, 3), dpi=300)  # High DPI for better resolution
    for i, name in enumerate(ordered_data):
        plt.plot(filtered_labels, filtered_cumulative_data[name], label=name, color=colors[i])  # No marker, filtered x and y

    # Add title, labels, and grid
    plt.title(title, fontsize=14)
    plt.xlabel("Number of output tokens used (tokens)")
    plt.ylabel("Proportion correct (Pass@token)")
    if log_scale:
        plt.xscale("log")  # Use logarithmic scale for the x-axis
    plt.grid(True)
    plt.legend()

    # Save as vector-based format if specified
    if save_as:
        plt.savefig(f"token_scaling.{save_as}", format=save_as, bbox_inches="tight")
        print(f"Figure saved as scaling_curves.{save_as}")
    else:
        # Show the figure
        plt.show()

def create_line_graph(
    data: dict[str, dict[int, float]],
    title: str = "Scaling curves",
    x_label: str = "Index",
    y_label: str = "Proportion",
    save_as: Optional[str] = "pdf",
    max_x: Optional[int] = None,
    x_is_log_scale: bool = False,
    is_smoothed_line: bool = False,
    plot_trendline: bool = False,
    trendline_start_x: Optional[int] = None
) -> None:
    labels = sorted(set(key for dist in data.values() for key in dist.keys() if key is not None))
    if max_x is not None:
        labels = [label for label in labels if label <= max_x]
    
    pdf_data = {key: [dist.get(label, 0) for label in labels] for key, dist in data.items()}
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(data)))
    
    plt.figure(figsize=(5, 3), dpi=300)
    legend_handles = []
    for i, (name, pdf_values) in enumerate(pdf_data.items()):
        if is_smoothed_line and len(labels) > 1:
            x_new = np.linspace(min(labels), max(labels), 300)
            spline = make_interp_spline(labels, pdf_values, k=3)
            y_smooth = spline(x_new)
            line, = plt.plot(x_new, y_smooth, color=colors[i], alpha=1.0)
        else:
            line, = plt.plot(labels, pdf_values, color=colors[i], alpha=1.0)
        
        legend_handles.append((line, name))  # Store legend handle with full opacity
        
        # Plot trendline if enabled
        if plot_trendline:
            valid_x = np.array(labels)
            valid_y = np.array(pdf_values)
            if trendline_start_x is not None:
                valid_indices = valid_x >= trendline_start_x
                valid_x = valid_x[valid_indices]
                valid_y = valid_y[valid_indices]
            
            if len(valid_x) > 1:
                coeffs = np.polyfit(valid_x, valid_y, 1)  # Linear fit
                trendline_y = np.polyval(coeffs, valid_x)
                plt.plot(valid_x, trendline_y, linestyle='dotted', color=colors[i], alpha=0.6)
    
    plt.title(title, fontsize=14)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    if x_is_log_scale:
        plt.xscale('log')
    
    plt.legend([handle for handle, _ in legend_handles], [name for _, name in legend_handles], fontsize=10)
    
    if save_as:
        filename = f"{title.replace(' ', '_').lower()}.{save_as}"
        plt.savefig(filename, format=save_as, bbox_inches="tight")
        print(f"Figure saved as {filename}")
    else:
        plt.show()

def create_box_plot(
    data: dict[str, list[float]],
    title: str = "Box Plot",
    x_label: str = "Categories",
    y_label: str = "Values",
    save_as: Optional[str] = "pdf"  # Optional file format to save the figure
) -> None:
    """
    Generate a box plot based on the provided data.

    Args:
        data (dict[str, list[float]]): A dictionary where keys are category names and values are lists of values for each category.
        title (str): The title of the plot.
        x_label (str): Label for the x-axis.
        y_label (str): Label for the y-axis.
        save_as (Optional[str]): The file format to save the plot. Default is "pdf".
    """
    # Extract keys and values
    categories = list(data.keys())
    values = [data[category] for category in categories]

    # Plotting
    plt.figure(figsize=(5, 3), dpi=300)  # High DPI for better resolution
    plt.boxplot(values, labels=categories, patch_artist=True, notch=True)

    # Add title, labels, and grid
    plt.title(title, fontsize=14)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Save the plot if a file format is specified
    if save_as:
        filename = f"{title.replace(' ', '_').lower()}.{save_as}"
        plt.savefig(filename, format=save_as, bbox_inches="tight")
        print(f"Figure saved as {filename}")
    else:
        # Show the plot
        plt.show()

def create_trendline_graph(
    data: dict[str, tuple[list, list]],
    degree: int = 2,
    shade_trend_region: bool = True,
    display_points: bool = True,
    confidence_alpha: float = 0.2,
    title: str = "Shaded trendline plot",
    x_label: str = "X values",
    y_label: str = "Y values",
    max_x: Optional[int] = None,
    x_is_log_scale: bool = False,
    save_as: Optional[str] = "pdf",
):
    """
    Plots polynomial trendlines for multiple datasets with shaded confidence intervals.
    
    Args:
        data (dict[str, tuple[list, list]]): Dictionary where keys are dataset names, and values are tuples of (x_list, y_list).
        degree (int): Degree of the polynomial fit.
        shade_trend_region (bool): Whether to shade the confidence interval around the trendline.
        display_points (bool): Whether to display the original data points.
        confidence_alpha (float): Transparency level of the confidence interval shading.
        title (str): Title of the plot.
        x_label (str): Label for the x-axis.
        y_label (str): Label for the y-axis.
        max_x (Optional[int]): Optional maximum x value to display on the x-axis.
        x_is_log_scale (bool): Toggle for logarithmic x-axis.
        save_as (Optional[str]): File format to save the figure (e.g., 'pdf', 'png').
    """
    plt.figure(figsize=(5, 3), dpi=300)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Set color scale (starting from a darker spectrum of Viridis)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(data)))
    
    for (label, (x, y)), color in zip(data.items(), colors):
        x = np.array(x)
        y = np.array(y)
        
        # Fit polynomial
        coeffs = np.polyfit(x, y, degree)
        poly_eq = np.poly1d(coeffs)
        
        # Generate smooth trendline
        x_smooth = np.linspace(min(x), max(x), 100)
        y_smooth = poly_eq(x_smooth)
        
        # Compute residuals & standard deviation
        y_pred = poly_eq(x)
        residuals = y - y_pred
        std_dev = np.std(residuals)
        
        # Confidence interval (95%)
        n = len(x)
        alpha = 0.05
        t_value = t.ppf(1 - alpha / 2, df=n - degree - 1)
        margin_error = t_value * std_dev
        y_upper = y_smooth + margin_error
        y_lower = y_smooth - margin_error
        
        # Scatter plot of original data
        if display_points:
            plt.scatter(x, y, color=color, alpha=0.7)
        
        # Trendline
        plt.plot(x_smooth, y_smooth, color=color, label=f'{label} Trendline', linewidth=2)
        
        # Shaded confidence region
        if shade_trend_region:
            plt.fill_between(x_smooth, y_lower, y_upper, color=color, alpha=confidence_alpha)
    
    # Layout settings
    plt.title(title, fontsize=14)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.legend(fontsize=10)
    
    if max_x:
        plt.xlim(right=max_x)
    
    if x_is_log_scale:
        plt.xscale("log")
    
    plt.tight_layout()
    
    # Save the graph if a file format is specified
    if save_as:
        filename = f"{title.replace(' ', '_').lower()}.{save_as}"
        plt.savefig(filename, format=save_as, bbox_inches="tight")
        print(f"Figure saved as {filename}")
    else:
        plt.show()

def log_reward_per_solution(solutions_path: str, max_problems: Optional[int] = None) -> dict[str, list[float]]:
    """
    Returns a dictionary mapping from task_id to a list of all rewards in that task's data_points.
    """
    task_id_to_rewards: dict[str, list[float]] = defaultdict(list)

    with open(solutions_path, 'r') as file:
        for i, line in enumerate(file):
            if max_problems is not None and i >= max_problems:
                break

            solution_dict = json.loads(line)
            # print(solution_dict.keys())  # Debug: check the keys in the solution_dict

            task_id = solution_dict.get("task_id")
            if task_id is None or "data_points" not in solution_dict:
                continue

            for point in solution_dict["data_points"]:
                reward = point.get("reward")
                if reward is not None:
                    task_id_to_rewards[task_id].append(reward)

    return dict(task_id_to_rewards)




def create_histogram_plot(
    data: list[float],
    title: str = "Histogram",
    x_label: str = "Value",
    y_label: str = "Frequency",
    bins: int = 20,
    save_as: Optional[str] = "pdf",  # Optional file format to save the figure
    add_normal_curve: bool = False   # Option to overlay a normal distribution curve
) -> None:
    """
    Generate a histogram plot based on the provided data.

    Args:
        data (list[float]): A list of numerical values to plot.
        title (str): The title of the plot.
        x_label (str): Label for the x-axis.
        y_label (str): Label for the y-axis.
        bins (int): Number of bins for the histogram.
        save_as (Optional[str]): The file format to save the plot. Default is "pdf".
        add_normal_curve (bool): Whether to overlay a normal distribution curve.
    """
    # Convert data to numpy array
    data_np = np.array(data)

    # Create figure
    plt.figure(figsize=(5, 3), dpi=300)

    # Use colors from viridis colormap
    cmap = plt.get_cmap("viridis")
    hist_color = cmap(0.6)
    curve_color = cmap(0.9)

    # Plot histogram
    counts, bins_edges, _ = plt.hist(data_np, bins=bins, edgecolor='black', alpha=0.75, color=hist_color, density=False)

    # Add normal distribution curve
    if add_normal_curve:
        mu, std = norm.fit(data_np)
        x = np.linspace(min(data_np), max(data_np), 1000)
        p = norm.pdf(x, mu, std)
        plt.plot(x, p, 'k--', color=curve_color, linewidth=2, label=f'N({mu:.2f}, {std:.2f})')
        plt.legend()

    # Add title, labels, and grid
    plt.title(title, fontsize=14)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Save or show
    if save_as:
        filename = f"{title.replace(' ', '_').lower()}.{save_as}"
        plt.savefig(filename, format=save_as, bbox_inches="tight")
        print(f"Figure saved as {filename}")
    else:
        plt.show()
        
def luminance(rgb) -> float:
    """Calculate perceived luminance of an RGB color (for text contrast)."""
    r, g, b = rgb[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b

def create_pie_plot(
    data: dict[str, dict[str, float]],
    save_as: Optional[str] = "pdf"
) -> None:
    """
    Generate a single figure with side-by-side pie charts using the viridis colormap,
    with text color adjusted for contrast.

    Args:
        data (dict[str, dict[str, float]]): Each key is a pie chart title,
                                            and the value is a dictionary mapping labels to values.
        save_as (Optional[str]): File format to save the figure. If None, shows the plot.
    """
    num_charts = len(data)
    fig, axs = plt.subplots(1, num_charts, figsize=(5 * num_charts, 4), dpi=300)

    if num_charts == 1:
        axs = [axs]

    for ax, (title, label_dict) in zip(axs, data.items()):
        labels = list(label_dict.keys())
        sizes = list(label_dict.values())

        cmap = cm.get_cmap("viridis")
        norm = [i / (len(sizes) - 1) if len(sizes) > 1 else 0.5 for i in range(len(sizes))]
        colors = [cmap(n) for n in norm]

        # Plot the pie and get back the wedges and text objects
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=140
        )

        for wedge, autotext in zip(wedges, autotexts):
            color = wedge.get_facecolor()
            auto_color = "white" if luminance(color) < 0.5 else "black"
            autotext.set_color(auto_color)
            autotext.set_fontsize(10)

        ax.set_title(title, fontsize=14)
        ax.axis("equal")

    plt.tight_layout()

    if save_as:
        filename = f"combined_pie_charts.{save_as}"
        plt.savefig(filename, format=save_as, bbox_inches="tight")
        print(f"Figure saved as {filename}")
    else:
        plt.show()

def produce_standard_charts(name_to_path: dict[str, str], max_problems: int):
    """
    Produce standard charts for solution statistics from multiple methods for comparison.
    """

    data_dict = {name: log_solution_stats(solutions_path=path, max_problems=max_problems) for name, path in name_to_path.items()}

    solved_index_frequency_data = {k: v['solved_index_frequency'] for k, v in data_dict.items()}
    create_index_graph(solved_index_frequency_data, title="Pass@k scaling curves on APPS", max_x=30)

    solved_output_token_frequency_data = {k: v['solved_output_token_frequency'] for k, v in data_dict.items()}
    create_token_graph(solved_output_token_frequency_data, title="Pass@token Scaling curves on APPS", min_token=1500)

    runtime_ratio_pie_data = {k: {"Model generation": v['model_to_total_runtime_ratio'], "Overhead": 1- v['model_to_total_runtime_ratio']} for k, v in data_dict.items()}
    create_pie_plot(runtime_ratio_pie_data, save_as="pdf")

    step_num_sample_frequency_data = {k: v['step_num_sample_frequency'] for k, v in data_dict.items() if k != "BoN"}
    create_line_graph(step_num_sample_frequency_data, title="Frequency of sampling different steps", x_label="Step number", y_label="Average sampling frequency")

    actual_partition_frequency_data = {k: v['actual_partition_step_frequency'] for k, v in data_dict.items() if k != "BoN"}
    create_line_graph(actual_partition_frequency_data, title="Frequency of (actual) partitons", x_label="Number of partitions", y_label="Partition frequency")

    total_partition_frequency_data = {k: v['total_partition_step_frequency'] for k, v in data_dict.items() if k != "BoN"}
    create_line_graph(total_partition_frequency_data, title="Frequency of (planned) partitons", x_label="Number of partitions", y_label="Partition frequency", x_is_log_scale=True, is_smoothed_line=True)

    step_average_reward_data = {k: v['step_to_average_mean_reward'] for k, v in data_dict.items() if k != "BoN"}
    create_line_graph(step_average_reward_data, title="Mean reward per step", x_label="Step number", y_label="Mean reward", plot_trendline=True, trendline_start_x=4)

    step_average_std_reward_data = {k: v['step_to_average_std_reward'] for k, v in data_dict.items() if k != "BoN"}
    create_line_graph(step_average_std_reward_data, title="Standard deviation of rewards per step", x_label="Step number", y_label="Reward std",  plot_trendline=True, trendline_start_x=4)