"""
@author: Ananda Francis
@file: mutators.py: Mutation agents that alter gene encoding for neural network architecture solutions
"""

import random as rnd
from tensorflow.keras import layers
from pprint import pprint as prtty
import uuid


def create_layer(input_size, layer_types=[], last_layer=False, specs=None):
  """
  purpose: create a Keras layer to add to sequential model
  params:
    input_size: neuron count of previous layer
    layer_types: list of specific types for function to selection from
    last_layer: boolean of if creating last hidden layer
    specs: dictionary of layer specifications including topology and hyperparameters
  output:
    tuple of Keras layer object, layer name, updated dictionary of specifications, neuron count
  """

  # intialize variables
  specifications = None
  activations = [
    'celu', 'elu', 'gelu', 'hard_sigmoid', 'hard_shrink', 'hard_tanh', 'hard_silu',
    'leaky_relu', 'linear', 'mish', 'relu', 'selu', 'silu',
    'sigmoid', 'softmax', 'softplus', 'softsign', 'soft_shrink', 'swish', 'tanh',
    'tanh_shrink'
  ]
  if last_layer:
      return_sequences = False
  else:
      return_sequences = True


  # select layer type
  if len(layer_types) > 0:
    layer = rnd.choice(layer_types)

  # ensure if last hidden layer, only selects layers that can remove temporal dimension
  else:
    if last_layer:
      return_sequences = False
      layer = rnd.choice([
        'LSTM', 'SimpleRNN', 'GRU', 'Flatten',
        'GlobalAveragePooling1D', 'GlobalMaxPooling1D'
      ])
    else:
      return_sequences = True
      layer = rnd.choice([
        'Dropout', 'Dense',                                                                              # Dense Layers
        'Normalization', 'SpectralNormalization',                                                        # Normalization Layers
        'SeparableConv1D', 'Conv1D', 'Conv1DTranspose',                                                  # Convolution Layers
        'MaxPooling1D', 'AveragePooling1D',                                                              # Pooling Layers
        'LSTM', 'SimpleRNN', 'GRU', 'Bidirectional',                                                     # Recurrent Layers
      ])


  # regular densely-connected NN layer
  if layer == 'Dense':
    if specs is None:
      units = rnd.randint(8, 48)
      activation = rnd.choice(activations)
    else:
      units = specs.get('units', rnd.randint(8, 48))
      activation = specs.get('activation', rnd.choice(activations))

    specifications = {}
    specifications['units'] = units
    specifications['activation'] = activation
    tf_layer = layers.Dense(units, activation=activation)
    output_size = units


  # preprocessing layer that normalizes continuous features
  elif layer == 'Normalization':
    tf_layer = layers.Normalization()
    output_size = input_size


  # performs spectral normalization on the weights of a target layer
  elif layer == 'SpectralNormalization':

    # only works with layers that have 'kernel' attribute
    wrapped_layer, name, specs, output_size = create_layer(input_size, ['Dense', 'Conv1D'], specs=specs)
    if wrapped_layer is None:
        raise ValueError("SpectralNormalization wrapper requires a valid wrapped_layer (must be Dense or Conv1D)")

    specifications = {}
    specifications['wrapped_layer'] = name
    specifications['return_sequences'] = return_sequences

    # copy specs of wrapped layer
    for k in specs.keys():
      specifications[k] = specs[k]

    tf_layer = layers.SpectralNormalization(wrapped_layer)


  # 1D convolution layer (e.g. temporal convolution)
  elif layer == 'Conv1D':
    if specs is None:
      filters = rnd.randint(8, 32)
      kernel_size = rnd.randint(3, 24)
      activation = rnd.choice(activations)
    else:
      filters = specs.get('filters', rnd.randint(8, 32))
      kernel_size = specs.get('kernel_size', rnd.randint(3, 24))
      activation = specs.get('activation', rnd.choice(activations))

    specifications = {}
    specifications['filters'] = filters
    specifications['kernel_size'] = kernel_size
    specifications['activation'] = activation
    tf_layer = layers.Conv1D(filters, kernel_size, activation=activation)
    output_size = filters


  # 1D separable convolution layer
  elif layer == 'SeparableConv1D':
    if specs is None:
      filters = rnd.randint(8, 32)
      kernel_size = rnd.randint(3, 24)
      activation = rnd.choice(activations)
    else:
      filters = specs.get('filters', rnd.randint(8, 32))
      kernel_size = specs.get('kernel_size', rnd.randint(3, 24))
      activation = specs.get('activation', rnd.choice(activations))

    specifications = {}
    specifications['filters'] = filters
    specifications['kernel_size'] = kernel_size
    specifications['activation'] = activation
    tf_layer = layers.SeparableConv1D(filters, kernel_size, activation=activation)
    output_size = filters


  # 1D transposed convolution layer
  elif layer == 'Conv1DTranspose':
    if specs is None:
      filters = rnd.randint(8, 32)
      kernel_size = rnd.randint(3, 24)
      activation = rnd.choice(activations)
    else:
      filters = specs.get('filters', rnd.randint(8, 32))
      kernel_size = specs.get('kernel_size', rnd.randint(3, 24))
      activation = specs.get('activation', rnd.choice(activations))

    specifications = {}
    specifications['filters'] = filters
    specifications['kernel_size'] = kernel_size
    specifications['activation'] = activation
    tf_layer = layers.Conv1DTranspose(filters, kernel_size, activation=activation)
    output_size = filters


  # Long Short-Term Memory layer - Hochreiter 1997
  elif layer == 'LSTM':
    if specs is None:
      units = rnd.randint(8, 48)
      recurrent_dropout = rnd.choice([0, rnd.uniform(0, 0.5)])
      activation = rnd.choice(activations)
      recurrent_activation = rnd.choice(activations)
    else:
      units = specs.get('units', rnd.randint(8, 48))
      recurrent_dropout = specs.get('recurrent_dropout_rate', rnd.choice([0, rnd.uniform(0, 0.5)]))
      activation = specs.get('activation', rnd.choice(activations))
      recurrent_activation = specs.get('recurrent_activation', rnd.choice(activations))

    specifications = {}
    specifications['units'] = units
    specifications['activation'] = activation
    specifications['recurrent_activation'] = recurrent_activation
    specifications['recurrent_dropout_rate'] = recurrent_dropout
    specifications['return_sequences'] = return_sequences

    tf_layer = layers.LSTM(
      units, activation = activation,
      recurrent_activation = recurrent_activation,
      recurrent_dropout = recurrent_dropout,
      return_sequences = return_sequences
    )
    output_size = units

  # Gated Recurrent Unit - Cho et al. 2014
  elif layer == 'GRU':
    if specs is None:
      recurrent_dropout = rnd.choice([0, rnd.uniform(0, 0.5)])
      units = rnd.randint(8, 48)
      activation = rnd.choice(activations)
      recurrent_activation = rnd.choice(activations)
    else:
      units = specs.get('units', rnd.randint(8, 48))
      recurrent_dropout = specs.get('recurrent_dropout_rate', rnd.choice([0, rnd.uniform(0, 0.5)]))
      activation = specs.get('activation', rnd.choice(activations))
      recurrent_activation = specs.get('recurrent_activation', rnd.choice(activations))

    specifications = {}
    specifications['units'] = units
    specifications['activation'] = activation
    specifications['recurrent_activation'] = recurrent_activation
    specifications['recurrent_dropout_rate'] = recurrent_dropout
    specifications['return_sequences'] = return_sequences

    tf_layer = layers.GRU(
      units, activation = activation,
      recurrent_activation = recurrent_activation,
      recurrent_dropout = recurrent_dropout,
      return_sequences = return_sequences
    )
    output_size = units


  # Fully-connected RNN where the output is to be fed back as the new input
  elif layer == 'SimpleRNN':
    if specs is None:
      units = rnd.randint(8, 48)
    else:
      units = specs.get('units', rnd.randint(8, 48))


    specifications = {}
    specifications['units'] = units
    specifications['return_sequences'] = return_sequences

    tf_layer = layers.SimpleRNN(units, return_sequences = return_sequences)
    output_size = units


  # Bidirectional wrapper for RNNs
  elif layer == 'Bidirectional':
    merge_mode = rnd.choice(["sum", "mul", "concat", "ave"])
    wrapped_layer, name, specs, output_size = create_layer(input_size, ['LSTM', 'GRU'], specs=specs)
    if wrapped_layer is None:
        raise ValueError("Bidirectional wrapper requires a valid wrapped_layer (must be LSTM or GRU)")

    specifications = {}
    specifications['merge_mode'] = merge_mode
    specifications['wrapped_layer'] = name
    specifications['return_sequences'] = return_sequences

    # copy specs of wrapped layer
    for k in specs.keys():
      specifications[k] = specs[k]

    tf_layer = layers.Bidirectional(wrapped_layer, merge_mode = merge_mode)


  # Max pooling operation for 1D temporal data
  elif layer == 'MaxPooling1D':
    if specs is None:
      pool_size = rnd.randint(1, 5)
      strides = rnd.randint(1, pool_size)
      padding = rnd.choice(['valid', 'same'])
    else:
      pool_size = specs.get('pool_size', rnd.randint(1, 5))
      strides = specs.get('strides', rnd.randint(1, pool_size))
      padding = specs.get('padding', rnd.choice(['valid', 'same']))

    specifications = {}
    specifications['pool_size'] = pool_size
    specifications['strides'] = strides
    specifications['padding'] = padding
    tf_layer = layers.MaxPooling1D(pool_size, strides, padding)
    output_size = input_size


  # Average pooling for temporal data
  elif layer == 'AveragePooling1D':
    if specs is None:
      pool_size = rnd.randint(1, 5)
      strides = rnd.randint(1, pool_size)
      padding = rnd.choice(['valid', 'same'])
    else:
      pool_size = specs.get('pool_size', rnd.randint(1, 5))
      strides = specs.get('strides', rnd.randint(1, pool_size))
      padding = specs.get('padding', rnd.choice(['valid', 'same']))

    specifications = {}
    specifications['pool_size'] = pool_size
    specifications['strides'] = strides
    specifications['padding'] = padding
    tf_layer = layers.AveragePooling1D(pool_size, strides, padding)
    output_size = input_size


  # Global average pooling operation for temporal data
  elif layer == 'GlobalAveragePooling1D':
    tf_layer = layers.GlobalAveragePooling1D()
    output_size = input_size


  # Global max pooling operation for temporal data
  elif layer == 'GlobalMaxPooling1D':
    tf_layer = layers.GlobalMaxPooling1D()
    output_size = input_size


  # Applies dropout to the input
  elif layer == 'Dropout':
    if specs is None:
      rate = rnd.random() / 3
    else:
      rate = specs['dropout_rate']

    specifications = {}
    specifications['dropout_rate'] = rate

    tf_layer = layers.Dropout(rate)
    output_size = input_size

  # collapse time dimension
  elif layer == 'Flatten':
    tf_layer = layers.Flatten()
    output_size = input_size


  else:
    raise ValueError(f"Layer '{layer}' not implemented in create_layer.")

  return tf_layer, layer, specifications, output_size


def config_update(
    sol, data, mutator, hidden_layer_count=None, hidden_layers=None, layer_names=None, specifications=None, outputs=None,
    loss_func=None, optimizer=None, epochs=None, batch_size=None, id=None, parent_id=None, train=True
  ):
    """
      purpose: create a new solution configuration
      params:
        train: boolean for if to train model or output config for parallel training
        **kwargs: all solution configuration specifications
      output:
        dictionary of configurations for newly reproduced solution architecture
    """

    new_configs = {

        # architecture
        'hidden_layer_count': hidden_layer_count if hidden_layer_count else sol.configuration['hidden_layer_count'],
        'hidden_layers': hidden_layers if hidden_layers else sol.configuration['hidden_layers'],
        'layer_names': layer_names if layer_names else sol.configuration['layer_names'],
        'layer_specifications': specifications if specifications else sol.configuration['layer_specifications'],
        'neurons_per_layer': outputs if outputs else sol.configuration['neurons_per_layer'],

        # hyperparameters
        'loss_function': loss_func if loss_func else sol.configuration['loss_function'],
        'optimizer': optimizer if optimizer else sol.configuration['optimizer'],
        'epochs': epochs if epochs else sol.configuration['epochs'],
        'batch_size': batch_size if batch_size else sol.configuration['batch_size'],

        # input data
        'input_size': sol.configuration['input_size'],
        'output_size': sol.configuration['output_size'],
        'feature_shape': sol.configuration['feature_shape'],
        'class_count': sol.configuration['class_count'],
        'labels_inorder': sol.configuration['labels_inorder'],

        # genetic information
        'id': id if id else uuid.uuid4(),
        'parent_id': parent_id if parent_id else sol.configuration['id'],
        'mutator': mutator if mutator else sol.configuration['mutator']
    }

    if not train:
        # return only the configuration dictionary (for parallel training)
        return new_configs

    # generate new solution and train from scratch
    new_sol = Solution(new_configs)
    new_sol.develop_model(data)

    return new_sol


@profile
def add_layer(sol, data):
  '''
  purpose: agent to add a layer to the neural network
  params:
    sol: Solution object containing hyperparameters, model, and metrics
    data: data dictionary with training and testing splits
  returns: new Solution Object
  '''
  print('\n\n\n')
  print(f'adding a layer to...')
  prtty(sol)
  print('--------------------------------')

  # get current configuration
  hidden_layer_count = sol.configuration['hidden_layer_count']
  neurons_per_layer = sol.configuration['neurons_per_layer']
  feature_shape = sol.configuration['feature_shape']


  # randomly select where to insert the new layer
  insert_after_idx = rnd.randint(-1, hidden_layer_count - 1)


  # determine input size for new layer (depends on if before or after first)
  if insert_after_idx == -1:
    prev_layer_size = feature_shape
  else:
    prev_layer_size = neurons_per_layer[insert_after_idx]


  # determine if this will be the last layer after insertion
  will_be_last = (insert_after_idx == hidden_layer_count - 1)


  # create new layer
  new_layer, name, specs, output_size = create_layer(prev_layer_size, last_layer=will_be_last)


  # add new layer information to architecture configuration
  hidden_layer_count = hidden_layer_count + 1
  layer_names = sol.configuration['layer_names'].copy()
  specifications = sol.configuration['layer_specifications'].copy()
  outputs = sol.configuration['neurons_per_layer'].copy()


  # insert new layer at the correct position (after insert_after_idx)
  insert_position = insert_after_idx + 1
  layer_names.insert(insert_position, name)
  specifications.insert(insert_position, specs)


  # extract integer from output_size (handle both tuple and int)
  if isinstance(output_size, tuple):
      output_int = output_size[1] if len(output_size) > 1 else output_size[0]
  elif isinstance(output_size, int):
      output_int = output_size
  else:
      raise ValueError(f"Unexpected output_size type: {type(output_size)}")
  outputs.insert(insert_position, output_int)


  # rebuild all layers from specifications
  hidden_layers = []
  input_size = feature_shape[1]
  temporal_removing_layers = ['LSTM', 'SimpleRNN', 'GRU', 'GlobalAveragePooling1D', 'GlobalMaxPooling1D']

  for i in range(hidden_layer_count):
    is_last = (i == hidden_layer_count - 1)
    layer, _, _, out_size = create_layer(input_size, [layer_names[i]], specs=specifications[i], last_layer = is_last)
    hidden_layers.append(layer)
    input_size = out_size


  # create new Solution with new layer information
  new_sol = config_update(
    sol, data, mutator='add_layer', hidden_layer_count=hidden_layer_count, hidden_layers=hidden_layers,
    layer_names=layer_names, specifications=specifications, outputs=outputs
  )

  return new_sol


@profile
def remove_layer(sol, data):
  '''
  purpose: agent to remove a layer to the neural network
  params:
    sol: Solution object containing configuration, model, and metrics
    data: data dictionary with training and testing splits
  returns: new Solution Object
  '''
  print('\n\n\n')
  if sol.configuration['hidden_layer_count'] <= 1:
    print(f'cannot remove layer - only {sol.configuration["hidden_layer_count"]} layers remaining')

    # randomly select different mutator
    print('selecting different mutator')
    mutator = rnd.choice([
      add_layer, swap_layers, grow_layer, shrink_layer, change_activation,
      change_optimizer, change_loss_func, change_batch_size,
      change_epochs
    ])
    return mutator(sol, data)

  else:
    print(f'removing a layer from...')
    prtty(sol)
    print('--------------------------------')

    # randomly select a layer to remove (can remove any layer including last)
    hidden_layer_count = sol.configuration['hidden_layer_count']
    loser = rnd.randint(0, hidden_layer_count-1)                    # allow removing any layer including last
    print('old hidden layer count: ', hidden_layer_count)
    print(f'removing layer at index {loser}')


    # copy the original configuration
    layer_names = sol.configuration['layer_names'].copy()
    specifications = sol.configuration['layer_specifications'].copy()
    outputs = sol.configuration['neurons_per_layer'].copy()

    # remove layer information from architecture
    hidden_layer_count -= 1
    layer_names.pop(loser)
    specifications.pop(loser)
    outputs.pop(loser)

    # rebuild hidden layers with new arrangement (same pattern as swap_layers, grow_layer, etc.)
    hidden_layers = []
    input_size = sol.configuration['feature_shape'][1]  # Start with feature_shape
    temporal_removing_layers = ['LSTM', 'SimpleRNN', 'GRU', 'Flatten', 'GlobalAveragePooling1D', 'GlobalMaxPooling1D']

    for i in range(hidden_layer_count):
      is_last = (i == hidden_layer_count - 1)
      layer, _, _, out_size = create_layer(input_size, [layer_names[i]], specs=specifications[i], last_layer = is_last)
      hidden_layers.append(layer)
      input_size = out_size

    # create new Solution with new layer information
    print('new hidden layer count: ', len(hidden_layers))
    new_sol = config_update(
      sol, data, mutator='remove_layer', hidden_layer_count=hidden_layer_count, hidden_layers=hidden_layers,
      layer_names=layer_names, specifications=specifications, outputs=outputs
    )
  return new_sol


@profile
def swap_layers(sol, data):
    '''
    purpose: agent to swap two layers in the neural network
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with swapped layers
    '''
    print('\n\n\n')
    print(f'swapping layers in...')
    prtty(sol)
    print('--------------------------------')

    # get current configuration
    hidden_layer_count = sol.configuration['hidden_layer_count']
    layer_names = sol.configuration['layer_names'].copy()
    specifications = sol.configuration['layer_specifications'].copy()
    outputs = sol.configuration['neurons_per_layer'].copy()

    # randomly select two different layers to swap (allow swapping with last layer)
    available_indices = list(range(hidden_layer_count))

    # need at least 2 layers available to swap
    if len(available_indices) < 2:
        print(f"cannot swap layers - only {len(available_indices)} swappable layer(s) available")
        print('selecting different mutator')
        # randomly select different mutator
        mutator = rnd.choice([
          add_layer, grow_layer, shrink_layer, change_activation,
          change_optimizer, change_loss_func, change_batch_size,
          change_epochs
        ])
        return mutator(sol, data)

    # randomly select two different layers to swap
    idx1, idx2 = rnd.sample(available_indices, 2)
    print(f'swapping layer {idx1} ({layer_names[idx1]}) with layer {idx2} ({layer_names[idx2]})')

    # swap all layer information
    layer_names[idx1], layer_names[idx2] = layer_names[idx2], layer_names[idx1]
    specifications[idx1], specifications[idx2] = specifications[idx2], specifications[idx1]
    outputs[idx1], outputs[idx2] = outputs[idx2], outputs[idx1]

    # rebuild hidden layers with new arrangement
    hidden_layers = []
    input_size = sol.configuration['feature_shape'][1]  # Start with feature_shape
    temporal_removing_layers = ['LSTM', 'SimpleRNN', 'GRU', 'Flatten', 'GlobalAveragePooling1D', 'GlobalMaxPooling1D']

    for i in range(hidden_layer_count):

      # determine if this is the last layer
      if i == hidden_layer_count - 1:

        is_last = (i == hidden_layer_count - 1)
        layer, _, _, out_size = create_layer(input_size, [layer_names[i]], specs=specifications[i], last_layer = is_last)
        hidden_layers.append(layer)
        input_size = out_size

    # create new solution
    new_sol = config_update(
        sol, data,
        mutator='swap_layers',
        hidden_layer_count=hidden_layer_count,
        hidden_layers=hidden_layers,
        layer_names=layer_names,
        specifications=specifications,
        outputs=outputs
    )

    return new_sol


@profile
def grow_layer(sol, data):
    '''
    purpose: agent to increase the number of neurons in a randomly selected layer
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with larger layer
    '''
    print('\n\n\n')
    print(f'growing a layer in...')
    prtty(sol)
    print('--------------------------------')

    # get current configuration
    hidden_layer_count = sol.configuration['hidden_layer_count']
    layer_names = sol.configuration['layer_names'].copy()
    specifications = sol.configuration['layer_specifications'].copy()
    outputs = sol.configuration['neurons_per_layer'].copy()

    # randomly select a layer to grow (that has units/filters)
    growable_layers = []
    for i in range(hidden_layer_count):
        layer_name = layer_names[i]
        if layer_name in [
          'Dense', 'LSTM', 'GRU', 'SimpleRNN', 'Conv1D', 'SeparableConv1D',
          'Conv1DTranspose',
        ]:
            growable_layers.append(i)

    if not growable_layers:
        print("no growable layers found")
        print('selecting different mutator')

        # randomly select different mutator
        mutator = rnd.choice([
          add_layer, swap_layers, change_activation, remove_layer,
          change_optimizer, change_loss_func, change_batch_size,
          change_epochs
        ])
        return mutator(sol, data)


    target_idx = rnd.choice(growable_layers)
    print(f'growing layer {target_idx} ({layer_names[target_idx]})')


    layer_name = layer_names[target_idx]

    if layer_name in ['Dense', 'LSTM', 'GRU', 'SimpleRNN']:
        old_units = specifications[target_idx]['units']
        new_units = rnd.randint(old_units + 1, old_units * 5)
        specifications[target_idx]['units'] = new_units
        outputs[target_idx] = new_units
        print(f'growing units from {old_units} to {new_units}')

    elif layer_name in ['Conv1D', 'SeparableConv1D', 'Conv1DTranspose']:
        old_filters = specifications[target_idx]['filters']
        new_filters = rnd.randint(old_filters + 1, old_filters * 5)
        specifications[target_idx]['filters'] = new_filters
        outputs[target_idx] = new_filters
        print(f'growing filters from {old_filters} to {new_filters}')

    # rebuild all layers from specifications
    hidden_layers = []
    input_size = sol.configuration['feature_shape'][1]

    for i in range(hidden_layer_count):
        is_last = (i == hidden_layer_count - 1)
        layer, _, _, out_size = create_layer(input_size, [layer_names[i]], specs=specifications[i], last_layer = is_last)
        hidden_layers.append(layer)
        input_size = out_size

    # create new solution
    new_sol = config_update(
        sol, data, mutator='grow_layer',
        hidden_layer_count=hidden_layer_count,
        hidden_layers=hidden_layers,
        layer_names=layer_names,
        specifications=specifications,
        outputs=outputs
    )

    return new_sol


@profile
def shrink_layer(sol, data):
    '''
    purpose: agent to decrease the number of neurons in a randomly selected layer
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with smaller layer
    '''
    print('\n\n\n')
    print(f'shrinking a layer in...')
    prtty(sol)
    print('--------------------------------')

    # get current configuration
    hidden_layer_count = sol.configuration['hidden_layer_count']
    layer_names = sol.configuration['layer_names'].copy()
    specifications = sol.configuration['layer_specifications'].copy()
    outputs = sol.configuration['neurons_per_layer'].copy()

    # randomly select a layer to shrink (that has units/filters)
    shrinkable_layers = []
    for i in range(hidden_layer_count):
        layer_name = layer_names[i]
        if layer_name in ['Dense', 'LSTM', 'GRU', 'SimpleRNN', 'Conv1D', 'SeparableConv1D', 'Conv1DTranspose']:
            shrinkable_layers.append(i)

    if not shrinkable_layers:
        print("no shrinkable layers found")
        print('selecting different mutator')

        # randomly select different mutator
        mutator = rnd.choice([
          add_layer, swap_layers, change_activation, remove_layer,
          change_optimizer, change_loss_func, change_batch_size,
          change_epochs
        ])
        return mutator(sol, data)

    target_idx = rnd.choice(shrinkable_layers)
    print(f'shrinking layer {target_idx} ({layer_names[target_idx]})')


    layer_name = layer_names[target_idx]

    if layer_name in ['Dense', 'LSTM', 'GRU', 'SimpleRNN']:
        old_units = specifications[target_idx]['units']
        min_units = max(4, old_units // 5)
        max_units = old_units - 1
        if min_units >= max_units:

            print(f"cannot shrink layer {target_idx} - units ({old_units}) too small")
            print('selecting different mutator')
            mutator = rnd.choice([
              add_layer, swap_layers, change_activation, remove_layer,
              change_optimizer, change_loss_func, change_batch_size,
              change_epochs, grow_layer
            ])
            return mutator(sol, data)
        new_units = rnd.randint(min_units, max_units)
        specifications[target_idx]['units'] = new_units
        outputs[target_idx] = new_units
        print(f'shrinking units from {old_units} to {new_units}')

    elif layer_name in ['Conv1D', 'SeparableConv1D', 'Conv1DTranspose']:
        old_filters = specifications[target_idx]['filters']

        min_filters = max(4, old_filters // 5)
        max_filters = old_filters - 1
        if min_filters >= max_filters:

            print(f"cannot shrink layer {target_idx} - filters ({old_filters}) too small")
            print('selecting different mutator')
            mutator = rnd.choice([
              add_layer, swap_layers, change_activation, remove_layer,
              change_optimizer, change_loss_func, change_batch_size,
              change_epochs, grow_layer
            ])
            return mutator(sol, data)
        new_filters = rnd.randint(min_filters, max_filters)
        specifications[target_idx]['filters'] = new_filters
        outputs[target_idx] = new_filters
        print(f'shrinking filters from {old_filters} to {new_filters}')

    # rebuild all layers from specifications
    hidden_layers = []
    input_size = sol.configuration['feature_shape'][1]
    temporal_removing_layers = ['LSTM', 'SimpleRNN', 'GRU', 'Flatten', 'GlobalAveragePooling1D', 'GlobalMaxPooling1D']

    for i in range(hidden_layer_count):
        is_last = (i == hidden_layer_count - 1)
        layer, _, _, out_size = create_layer(input_size, [layer_names[i]], specs=specifications[i], last_layer = is_last)
        hidden_layers.append(layer)
        input_size = out_size
        hidden_layers.append(layer)

    # create new solution
    new_sol = config_update(
        sol, data,
        mutator='shrink_layer',
        hidden_layer_count=hidden_layer_count,
        hidden_layers=hidden_layers,
        layer_names=layer_names,
        specifications=specifications,
        outputs=outputs
    )

    return new_sol


@profile
def change_activation(sol, data):
    '''
    purpose: agent to change the activation function of a randomly selected layer
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with different activation
    '''
    print('\n\n\n')
    print(f'changing activation function in...')
    prtty(sol)
    print('--------------------------------')

    # get current configuration
    hidden_layer_count = sol.configuration['hidden_layer_count']
    layer_names = sol.configuration['layer_names'].copy()
    specifications = sol.configuration['layer_specifications'].copy()
    outputs = sol.configuration['neurons_per_layer'].copy()

    # available activations
    activations = [
      'celu', 'elu', 'gelu', 'hard_sigmoid', 'hard_shrink', 'hard_tanh', 'hard_silu',
      'leaky_relu', 'linear', 'mish', 'relu', 'selu', 'silu',
      'sigmoid', 'softmax', 'softplus', 'softsign', 'soft_shrink', 'swish', 'tanh',
      'tanh_shrink'
    ]

    recurrent_activations = activations

    # find layers with activation functions
    layers_with_activation = []
    for i in range(hidden_layer_count):
        if specifications[i] is not None and 'activation' in specifications[i]:
            layers_with_activation.append(i)

    if not layers_with_activation:
        print("no layers with activation functions found")
        print('selecting different mutator')

        # randomly select different mutator
        mutator = rnd.choice([
          add_layer, swap_layers, remove_layer,
          change_optimizer, change_loss_func, change_batch_size,
          change_epochs, grow_layer, shrink_layer
        ])
        return mutator(sol, data)

    target_idx = rnd.choice(layers_with_activation)
    layer_name = layer_names[target_idx]
    print(f'changing activation for layer {target_idx} ({layer_name})')

    # change activation
    current_activation = specifications[target_idx]['activation']
    new_activation = rnd.choice([a for a in activations if a != current_activation])
    specifications[target_idx]['activation'] = new_activation
    print(f'changing activation from {current_activation} to {new_activation}')

    # also change recurrent_activation for RNN layers if present
    if 'recurrent_activation' in specifications[target_idx]:
        current_rec_activation = specifications[target_idx]['recurrent_activation']
        new_rec_activation = rnd.choice([a for a in recurrent_activations if a != current_rec_activation])
        specifications[target_idx]['recurrent_activation'] = new_rec_activation
        print(f'changing recurrent activation from {current_rec_activation} to {new_rec_activation}')

    # rebuild all layers from specifications
    hidden_layers = []
    input_size = sol.configuration['feature_shape'][1]
    temporal_removing_layers = ['LSTM', 'SimpleRNN', 'GRU', 'Flatten', 'GlobalAveragePooling1D', 'GlobalMaxPooling1D']

    for i in range(hidden_layer_count):
        is_last = (i == hidden_layer_count - 1)
        layer, _, _, out_size = create_layer(input_size, [layer_names[i]], specs=specifications[i], last_layer = is_last)
        hidden_layers.append(layer)
        input_size = out_size
        
    # create new solution
    new_sol = config_update(
        sol, data, mutator='change_activation',
        hidden_layer_count=hidden_layer_count,
        hidden_layers=hidden_layers,
        layer_names=layer_names,
        specifications=specifications,
        outputs=outputs
    )

    return new_sol


@profile
def change_optimizer(sol, data):
    '''
    purpose: agent to change the optimizer
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with different optimizer
    '''
    print('\n\n\n')
    print(f'changing optimizer in...')
    prtty(sol)
    print('--------------------------------')

    # available optimizers
    optimizers = ['adamax', 'adadelta','ftrl', 'lamb',  'nadam', 'rmsprop',
                'sgd', 'adagrad', 'lion',  'adamw', 'adafactor', 'adam']


    # select a different optimizer
    current_optimizer = sol.configuration['optimizer']
    new_optimizer = rnd.choice([opt for opt in optimizers if opt != current_optimizer])
    print(f'changing optimizer from {current_optimizer} to {new_optimizer}')

    # create new solution with updated optimizer
    new_sol = config_update(sol, data, mutator='change_optimizer', optimizer=new_optimizer)

    return new_sol


@profile
def change_epochs(sol, data):
    '''
    purpose: agent to change the number of training epochs
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with different epoch count
    '''
    print('\n\n\n')
    print(f'changing epochs in...')
    prtty(sol)
    print('--------------------------------')

    current_epochs = sol.configuration['epochs']

    # randomly increase or decrease epochs
    change = rnd.randint(-20, 20)
    new_epochs = max(3, min(60, current_epochs + change))

    print(f'changing epochs from {current_epochs} to {new_epochs}')

    # create new solution with updated epochs
    new_sol = config_update(sol, data, mutator='change_epochs', epochs=new_epochs)

    return new_sol


@profile
def change_batch_size(sol, data):
    '''
    purpose: agent to change the batch size
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with different batch size
    '''
    print('\n\n\n')
    print(f'changing batch size in...')
    prtty(sol)
    print('--------------------------------')

    current_batch_size = sol.configuration['batch_size']

    # randomly increase or decrease batch size
    change = rnd.randint(-50, 50)
    new_batch_size = max(32, min(256, current_batch_size + change))

    print(f'changing batch size from {current_batch_size} to {new_batch_size}')

    # create new solution with updated batch size
    new_sol = config_update(sol, data, mutator='change_batch_size', batch_size=new_batch_size)

    return new_sol


@profile
def change_loss_func(sol, data):
    '''
    purpose: agent to change the loss function
    params:
        sol: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with different loss function
    '''
    print('\n\n\n')
    print(f'changing loss function in...')
    prtty(sol)
    print('--------------------------------')

    # available loss functions
    loss_functions = ['categorical_crossentropy', 'categorical_focal_crossentropy', 'kl_divergence']

    # select a different loss function
    current_loss = sol.configuration['loss_function']
    new_loss = rnd.choice([loss for loss in loss_functions if loss != current_loss])
    print(f'changing loss function from {current_loss} to {new_loss}')

    # create new solution with updated loss function
    new_sol = config_update(sol, data, mutator='change_loss_func', loss_func=new_loss)

    return new_sol


@profile
def crossover(sol1, sol2, data):
    '''
    purpose: agent to crossover two solutions
    params:
        sol1: Solution object containing configuration, model, and metrics
        sol2: Solution object containing configuration, model, and metrics
        data: data dictionary with training and testing splits
    returns: new Solution Object with crossover of two solutions
    '''
    print('\n\n\n')
    print(f'crossover in...')
    prtty(sol1)
    prtty(sol2)
    print('--------------------------------')

    # extract architecture from solution 1
    hidden_layer_count = sol1.configuration['hidden_layer_count']
    hidden_layers = sol1.configuration['hidden_layers']
    layer_names = sol1.configuration['layer_names']
    specifications = sol1.configuration['layer_specifications']
    outputs = sol1.configuration['neurons_per_layer']

    # extract hyperparameters from solution 2
    loss_func = sol2.configuration['loss_function']
    optimizer = sol2.configuration['optimizer']
    epochs = sol2.configuration['epochs']
    batch_size = sol2.configuration['batch_size']

    # genetic information
    id = uuid.uuid4()
    id1 = sol1.configuration['id']
    id2 = sol2.configuration['id']
    parent_id = f'{id1} & {id2}'

    # create new solution with crossover of architecture and hyperparameters
    new_sol = config_update(
      sol1, data, mutator='crossover',
      hidden_layer_count=hidden_layer_count, hidden_layers=hidden_layers,
      layer_names=layer_names, specifications=specifications, outputs=outputs,
      loss_func=loss_func, optimizer=optimizer, epochs=epochs, batch_size=batch_size,
      id=id, parent_id=parent_id
    )

    return new_sol
