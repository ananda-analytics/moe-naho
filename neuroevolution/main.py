"""
@author: Ananda Francis
@file: main.py : runs the multi-objective evolutionary neural architecture and hyperparameter search algorithm
"""

# cnfigure GPU BEFORE any TensorFlow imports
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings

import tensorflow as tf

# configure GPU memory growth BEFORE any other operations
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Configured {len(gpus)} GPU(s) with memory growth")
    except RuntimeError as e:
        print(f"GPU already initialized: {e}")

from pprint import pprint as prtty
import numpy as np
import random as rnd
import uuid
import pandas as pd
import ast

def main():

    # intialize data for model development
    data = np.load("drive/MyDrive/outputs/language_dataset.npz", allow_pickle=True)
    labels_inorder = data['labels_inorder']
    _, class_count = data['train_labels'].shape
    feature_shape = data['train_features'].shape[1:]

    # output dataset information
    print(f"train set: {data['train_features'].shape}")
    print(f"validation set: {data['val_features'].shape}")
    print(f"test set: {data['test_features'].shape}")
    print(f'class count: {class_count}, feature shape: {feature_shape}', '\n\n')
    print(f'classes (in encoding order): {labels_inorder}')

    # initialize environment
    env = Environment()

    # initialize objectives to minimize
    env.add_fitness_criteria("unfairness", unfairness)
    env.add_fitness_criteria("misclassification", misclassification)
    env.add_fitness_criteria("complexity", complexity)
    env.add_fitness_criteria("resource_utilization", resource_utilization)

    # register agents (repeatedly for those you want to increase likelihood of mutating existing solutions)
    env.add_agent("add_layer1", add_layer)
    env.add_agent("add_layer2", add_layer)
    env.add_agent("add_layer3", add_layer)
    env.add_agent("remove_layer1", remove_layer)
    env.add_agent("remove_layer2", remove_layer)
    env.add_agent("remove_layer3", remove_layer)
    env.add_agent("swap_layers1", swap_layers)
    env.add_agent("swap_layer2", swap_layers)
    env.add_agent("swap_layers3", swap_layers)

    env.add_agent("grow_layer1", grow_layer)
    env.add_agent("grow_layer2", grow_layer)
    env.add_agent("shrink_layer1", shrink_layer)
    env.add_agent("shrink_layer2", shrink_layer)
    env.add_agent("change_activation1", change_activation)
    env.add_agent("change_activation2", change_activation)
    env.add_agent("crossover1", crossover)
    env.add_agent("crossover2", crossover)

    env.add_agent("change_loss_func", change_loss_func)
    env.add_agent("change_optimizer", change_optimizer)

    env.add_agent("change_epochs", change_epochs)
    env.add_agent("change_batch_size", change_batch_size)




    # register dataset
    env.add_dataset(data, class_count, feature_shape)
    print('environment initialized\n\n')


    # initalize population with small Pure RNNs
    start_pop = pd.read_csv('drive/MyDrive/outputs/initial-rnns.csv')
    list_cols = [
        'layer_names', 'units', 'activation', 'recurrent_activation', 'recurrent_dropout'
    ]
    for col in list_cols:
        start_pop[col] = start_pop[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    print('succesfully loaded population file\n\n')
    # start_pop = start_pop.head()

    # intialize solutions
    configurations = []
    for i in range(len(start_pop)):

        hidden_layer_count = start_pop.hidden_layer_count.iloc[i]
        hidden_layers, layer_names, specifications, outputs = [], [], [], []
        input_size = feature_shape[1]

        for j in range(hidden_layer_count):

            # randomize activation function and units
            activation = start_pop.activation.iloc[i][j]
            recurrent_activation = start_pop.recurrent_activation.iloc[i][j]
            units = int(start_pop.units.iloc[i][j])
            recurrent_dropout = start_pop.recurrent_dropout.iloc[i][j]
            is_last_hidden = (j == hidden_layer_count - 1)
            layer_specs = {
                'activation': activation,
                'recurrent_activation': recurrent_activation,
                'units': units,
                'recurrent_dropout_rate': recurrent_dropout,
                'return_sequences': not is_last_hidden
            }
            rnn_layer = [start_pop.layer_names.iloc[i][j]]

            # create hidden layers
            if j == hidden_layer_count - 1:

                # create last hidden layer
                last_hidden_layer, name, specs, output_size = create_layer(input_size, rnn_layer, last_layer=True, specs=layer_specs)

                # add last hidden layer to list of hidden layers
                hidden_layers.append(last_hidden_layer)
                layer_names.append(name)
                specifications.append(specs)
                outputs.append(output_size)

            else:
                # intialize models with only recurrent layers
                layer, name, specs, output_size = create_layer(input_size, rnn_layer, last_layer=False, specs=layer_specs)
                hidden_layers.append(layer)
                layer_names.append(name)
                specifications.append(specs)
                outputs.append(output_size)
                input_size = output_size # (feature_shape[0], units)

                # make sure sequencing has expected units
                units = output_size

        configuration = {

            # architecture specifications
            'hidden_layer_count': hidden_layer_count,
            'hidden_layers': hidden_layers,
            'layer_names': layer_names,
            'layer_specifications': specifications,
            'neurons_per_layer': outputs,


            # hyperparameters
            'loss_function': start_pop.loss_function.iloc[i],
            'optimizer': start_pop.optimizer.iloc[i],

            'epochs': start_pop.epochs.iloc[i],
            'batch_size': start_pop.batch_size.iloc[i],


            # input data specifications
            'input_size': input_size,
            'output_size': class_count,
            'feature_shape': feature_shape,
            'class_count': class_count,
            'labels_inorder': labels_inorder,


            # genetic information
            'id': uuid.uuid4(),
            'parent_id': 'start',
            'mutator': 'genesis'
        }
        prtty(configuration)
        sol = Solution(configuration)
        configurations.append(sol)

    print('architectures and hyperparameters defined\n\n')

    # convert Solution objects to configuration dictionaries for parallel training
    config_dicts = [sol.configuration for sol in configurations]

    # train all initial solutions in parallel
    print('Training initial 20 solutions in parallel...\n')
    trained_solutions = train_solutions_parallel(config_dicts, data, max_workers=3, use_gpu=True)

    # add all trained solutions to environment
    for sol in trained_solutions:
        if sol is not None:
            env.add_solution(sol)

    print(f'\n:) {len(trained_solutions)} solutions trained and added to population\n\n')


    # run the optimizer
    # solutions_per_generation=10 means 10 solutions per round, trained in parallel
    duration = 300
    env.evolve(n=10**9, dom=3, status=4, viol=1, time_limit=duration, reset=True, solutions_per_generation=50)


if __name__ == "__main__":
    main()