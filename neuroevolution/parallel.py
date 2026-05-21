"""
@author: Ananda Francis
@file: parallel.py : configures and manages GPUs to train multiple neural network architectures in paralell
Note: AI Used to Debugging During Runtime Errors
"""

import tensorflow as tf
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import os

def configure_gpu():
    """
    purpose: configure GPU to allow memory growth for parallel training to allow multiple models
    params: None
    output: None
    """
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

            # get GPU name to determine optimal parallel workers
            gpu_details = tf.config.experimental.get_device_details(gpus[0]) if hasattr(tf.config.experimental, 'get_device_details') else {}
            gpu_name = gpu_details.get('device_name', 'Unknown') if gpu_details else 'Unknown'
            print(f" ) ....Configured Successful {len(gpus)} GPU(s) with memory growth")
            print(f"  GPU Name: {gpu_name}")
            return gpu_name
        except RuntimeError as e:

            # GPU already initialized
            print(f"!!!! GPU already initialized (this is OK if configured at startup): {e}")
            return None
    else:
        print("!!!! No GPU detected, using CPU")
        return None

def get_optimal_workers(gpu_name=None, num_configs=10):

    """
    purpose: determine optimal number of parallel workers based on GPU type
    params:
          gpu_name: GPU name string (e.g., 'A100', 'L4', 'T4')
          num_configs: Number of configurations to train
    output:
          Optimal number of workers (conservative to avoid CUDA conflicts)
    """
    if gpu_name is None:
        # CPU or unknown - very conservative
        return min(2, num_configs)

    gpu_name_upper = gpu_name.upper()

    if 'A100' in gpu_name_upper:
        # A100 has 40GB - but still limit to 3-4 to avoid CUDA conflicts
        return min(4, num_configs)
    elif 'L4' in gpu_name_upper:
        # L4 has 24GB - limit to 3
        return min(3, num_configs)
    elif 'T4' in gpu_name_upper:
        # T4 has 16GB - limit to 2
        return min(2, num_configs)
    else:
        # unknown GPU - very conservative
        return min(2, num_configs)

# global lock for thread-safe operations
training_lock = threading.Lock()

def train_solution_worker(sol_config_dict, data, gpu_id=None):
    """
    purpose: worker function to train a single solution
    params:
          sol_config_dict: Solution configuration dictionary
          data: Dataset dictionary
          gpu_id: Optional GPU device ID (for multi-GPU setups)
    outputs:
          Trained Solution object
    """
    # set GPU device if specified
    if gpu_id is not None:
        with tf.device(f'/GPU:{gpu_id}'):
            return _train_single_solution(sol_config_dict, data)
    else:
        return _train_single_solution(sol_config_dict, data)

def _train_single_solution(sol_config_dict, data):
    """
    purpose: supporting function to train a single solution
    params:
      sol_config_dict: Solution configuration dictionary
      data: Dataset dictionary
    output: trained Solution object
    """
    try:
        # create solution from configuration
        sol = Solution(sol_config_dict)

        # train the model
        sol.develop_model(data)

        return sol
    except Exception as e:
        print(f"Error training solution {sol_config_dict.get('id', 'unknown')}: {e}")
        import traceback
        traceback.print_exc()
        return None

def train_solutions_parallel(configurations, data, max_workers=None, use_gpu=True):
    """
    purpose: train multiple solutions in parallel using GPU. Optimized for Colab GPUs (A100, L4, T4).
    params:
        configurations: List of solution configuration dictionaries
        data: Dataset dictionary
        max_workers: max number of parallel workers (auto-detected if None)
        use_gpu: boolean for if to use GPU (default: True)
    output:
        list of trained Solution objects (None for failed trainings)
    """
    gpu_name = None
    if use_gpu:
        gpu_name = configure_gpu()
        gpus = tf.config.experimental.list_physical_devices('GPU')
        num_gpus = len(gpus) if gpus else 0
        if num_gpus == 0:
            print("⚠ No GPU available, falling back to CPU")
            use_gpu = False

    # determine number of workers
    if max_workers is None:
        max_workers = get_optimal_workers(gpu_name, len(configurations))

    print(f"Training {len(configurations)} solutions in batches of {max_workers}...")

    trained_solutions = []

    # train in batches to avoid CUDA stream conflicts
    for i in range(0, len(configurations), max_workers):
        batch = configurations[i:i+max_workers]
        batch_num = (i // max_workers) + 1
        total_batches = (len(configurations) + max_workers - 1) // max_workers

        print(f"\n--- Batch {batch_num}/{total_batches}: Training {len(batch)} solutions ---")

        # use threadPoolExecutor for this batch
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:

            # submit batch training tasks
            future_to_config = {
                executor.submit(train_solution_worker, config, data): config
                for config in batch
            }

            # collect results as they complete
            for future in as_completed(future_to_config):
                config = future_to_config[future]
                try:
                    sol = future.result()
                    if sol is not None:
                        trained_solutions.append(sol)
                        print(f":) Completed training solution {sol.__repr__()}")
                    else:
                        print(f"!!! Failed to train solution")
                except Exception as e:
                    print(f"!!! Exception training solution {config.get('id', 'unknown')}: {e}")
                    import traceback
                    traceback.print_exc()

        # clear GPU memory between batches to prevent accumulation
        if use_gpu and i + max_workers < len(configurations):
            tf.keras.backend.clear_session()
            import gc
            gc.collect()
            print("  Cleared GPU memory cache")

    print(f"\n: ) Completed batch training: {len(trained_solutions)}/{len(configurations)} successful")
    return trained_solutions