"""
@author: Ananda Francis
@file: solution.py A Solution class to support gene encoding and fitness evaluation of neural network architecture candidate solutions in MOEA
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import time
from sklearn.metrics import confusion_matrix
from keras import optimizers
import uuid
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import os

class Solution:

    def __init__(self, configuration, metrics=None, model=None):
        """
        purpose: instantiate solution object
        params:
          configuration: dictionary of configurations for architecture and hyperparameters
          data: dictionary of dataset (test, train, and validation splits)
          model: Keras model object of configurations
          metrics: dictionary of performance metrics
        output:
        """
        # constructor inputs to state variables
        self.configuration = configuration
        self.model = model
        self.metrics = metrics if metrics is not None else {}


    def develop_model(self, data):
        """
        purpose: compile, train and test model object based on hyperparameters
        params:
          data: dictionary with key, value pairs for training, testing and validation splits
        output: None
        """

        print('starting model development')

        # intialize timer
        start_time = time.time()

        # get configuration specifications
        hidden_layer_count = self.configuration['hidden_layer_count']
        hidden_layers = self.configuration['hidden_layers']
        layer_names = self.configuration['layer_names']

        loss_function = self.configuration['loss_function']
        optimizer = self.configuration['optimizer']

        feature_shape = self.configuration['feature_shape']
        class_count = self.configuration['class_count']

        epochs = self.configuration['epochs']
        batch_size = self.configuration['batch_size']

        print('loaded configuration specifications')


        # intialize the model
        self.model = keras.Sequential()


        # initialize input layer
        self.model.add(layers.InputLayer(shape=(feature_shape)))
        print('initialized input layer')


        # add hidden layers
        print(f'adding {hidden_layer_count} hidden layers')
        for i in range(len(hidden_layers)):
            layer = hidden_layers[i]
            name = layer_names[i]
            self.model.add(layer)
            print(f"    Added Layer {i}: {name} - Output: {self.model.output_shape}")
        print(f'finished adding hidden layers')

        # check for 3D output at the end of hidden layers and add a time collapsing layer
        dim_reduction_layer_name = rnd.choice(['Flatten', 'GlobalAveragePooling1D', 'GlobalMaxPooling1D'])
        dim_redux_dict = {
            'Flatten': layers.Flatten(),
            'GlobalAveragePooling1D': layers.GlobalAveragePooling1D(),
            'GlobalMaxPooling1D': layers.GlobalMaxPooling1D()
        }
        dim_reduction_layer = dim_redux_dict[dim_reduction_layer_name]

        last_layer_output_shape = self.model.output_shape
        if len(last_layer_output_shape) == 3:
            self.model.add(dim_reduction_layer)
            print(f'    Added {dim_reduction_layer_name} layer with {self.model.output_shape} output')

            self.configuration['hidden_layer_count'] += 1
            self.configuration['hidden_layers'].append(dim_reduction_layer)
            self.configuration['layer_names'].append(dim_reduction_layer_name)
            self.configuration['layer_specifications'].append({})
            self.configuration['neurons_per_layer'].append(self.model.output_shape)

        self.configuration['output_shape'] = self.model.output_shape



        # add output layer for multi-class classification
        self.model.add(layers.Dense(class_count, activation='softmax'))
        print(f'added output layer')


        # compile the model
        optimizer_dict = {
            'adam': optimizers.Adam(), 'sgd': optimizers.SGD(), 'rmsprop':  optimizers.RMSprop(),
            'adamw': optimizers.AdamW(), 'adadelta':  optimizers.Adadelta(), 'adagrad': optimizers.Adagrad(),
            'adamax': optimizers.Adamax(), 'adafactor': optimizers.Adafactor(), 'nadam': optimizers.Nadam(),
            'ftrl': optimizers.Ftrl(), 'lion': optimizers.Lion(), 'lamb': optimizers.Lamb()
        }
        optimizer_func = optimizer_dict[optimizer]
        self.model.compile(optimizer=optimizer_func,
                      loss=loss_function
        )
        print(f'compiled model')


        # train the model
        print('starting model training')
        self.model.fit(data['train_features'], data['train_labels'], epochs=epochs, batch_size=batch_size, verbose=0)
        print(f'trained model')


        # evaluate model on test data
        print('starting model evaluation')
        self._calculate_metrics(data['test_features'], data['test_labels'], class_count, data['labels_inorder'])
        print(f'evaluated model')


        # calculate remaining metrics
        development_duration = time.time() - start_time
        self.metrics['development_time'] = development_duration


        # print results
        print(f'model development took {development_duration} secs') # and used {ram_mb} MB of RAM')


    def _calculate_metrics(self, X, y, class_count, labels_inorder):
        """
        purpose: evaluate the model based on 24 secondary objectives
        params:
          X: numpy.array of input data from test split
          y: numpy.array of sample labels from test split
          class_count: number of classes in classification task
          model: trained model object
          labels_inorder: list of label names in order of their corresponding binary array from one-hot encoding
        output:
          None, calculates metrics and stores them in self.metrics instance variable
        """

        # calculate latency (number of seconds to predict a single sample)
        start = time.time()
        single_pred = self.model.predict(X[:1], verbose=0)
        latency = time.time() - start
        self.metrics['latency'] = latency


        # calculate throughput
        # no. of samples model can predict per second with batch size of 32 and test set size of 1152
        batch_size = 32
        batch_times, batch_sizes = [], []
        num_samples = len(X)
        remainder = num_samples % batch_size
        num_samples -= remainder
        for i in range(0, num_samples, batch_size):
            batch = X[i:i+batch_size]
            t0 = time.time()
            _ = self.model.predict(batch, verbose=0)
            t1 = time.time()
            batch_times.append(t1 - t0)
            batch_sizes.append(len(batch))
        self.metrics['throughput'] = sum(batch_sizes)/sum(batch_times)



        # evaluate the model on the test set
        loss = self.model.evaluate(X, y, verbose=0)
        y_pred_probs = self.model.predict(X, verbose=0)
        y_pred = y_pred_probs.argmax(axis=1)
        y_true = y.argmax(axis=1)                                                                                           # multi-class classification



        # core confusion-matrix derived metrics
        cm = confusion_matrix(y_true, y_pred)
        cm_dict = {}
        total = cm.sum()
        for i in range(class_count):
            language = labels_inorder[i]
            tp = cm[i][i]                                                                                                   # you predicted me and i was there
            fp = cm[:, i].sum() - tp                                                                                        # you predicted me and i wasn't there
            fn = cm[i].sum() - tp                                                                                           # you didn't predict me and i was there
            tn = total - (tp + fp + fn)                                                                                     # you didn't predict me and i wasn't there

            accuracy = (tp + tn) / total                                                                                    # use as a rough indicator of model training progress
            recall_tpr = tp / (tp + fn) if (tp + fn) != 0 else 0                                                            # use when fn (type II) are more expensive than fp (type I) i.e. medicine
            fpr = fp / (fp + tn) if (fp + tn) != 0 else 0                                                                   # use when fp (type I) are more expensive than fn (type II)
            precision = tp / (tp + fp) if (tp + fp) != 0 else 0                                                             # use when it's very important for positive predictions to be accurate
            f1 = 2 * (precision * recall_tpr) / (precision + recall_tpr) if (precision + recall_tpr) != 0 else 0



            # map results to metrics
            cm_dict[language] = {
                'true_pos': tp, 'true_neg': tn, 'false_pos': fp, 'false_neg': fn,
                'accuracy': accuracy, 'recall': recall_tpr, 'false_pos_rate': fpr,
                'precision': precision, "f1": f1
            }


        # save confusion matrix to file
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_inorder)
        disp.plot(cmap='Blues')
        plt.title(f'CM for {self._shorthand_repr()} model')                                                                   # use shorthand repr to avoid long string length
        plt.tight_layout()
        id_str = str(self.configuration['id'])
        vis_dir = "drive/MyDrive/outputs/visualizations/confusion_matrices"
        os.makedirs(vis_dir, exist_ok=True)
        plt.savefig(f'{vis_dir}/{id_str}.png', dpi=300)
        plt.close()
        print(f'saved confusion matrix to file')


        # save confusion matrix values for each class
        class_index_dict = {
            i: language for i, language in enumerate(labels_inorder)
        }
        for i in range(class_count):
            for j in range(class_count):
                self.metrics[class_index_dict[i] + '_4_' + class_index_dict[j]] = cm[i][j]


        # add individual class performance
        for language in labels_inorder:
            for key, value in cm_dict[language].items():
                self.metrics[f'{language}_{key}'] = value


        # add overall model performance
        self.metrics['loss'] = 999999 if np.isnan(loss) else loss
        self.metrics['precision_macro'] = np.mean([self.metrics[l+'_precision'] for l in labels_inorder])
        self.metrics['recall_macro'] = np.mean([self.metrics[l+'_recall'] for l in labels_inorder])
        self.metrics['f1_macro'] = np.mean([self.metrics[l+'_f1'] for l in labels_inorder])
        self.metrics['accuracy_macro'] = np.mean([self.metrics[l+'_accuracy'] for l in labels_inorder])




    def validate_model(self, data):
        """
        purpose: evaluate model on validation data
        params: None
        output: None
        """
        if self.model == None:
            self.develop_model(data)

        # evaluate model on unseen data
        self._calculate_metrics(data['val_features'], data['val_labels'],
                               self.configuration['class_count'], data['labels_inorder'])


    def to_dict(self):
        """
        purpose: convert solution object to dictionary without model object for easy archiving
        params: None
        output: dictionary
        Note: AI USED FOR DEBUGGING
        """
        def safe_convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, uuid.UUID):
                return str(obj)
            elif isinstance(obj, dict):
                return {k: safe_convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [safe_convert(v) for v in obj]
            else:
                return obj

        json_serializable_configs = {k: safe_convert(v) for k, v in self.configuration.items() if k != 'hidden_layers'}
        json_serializable_metrics = {k: safe_convert(v) for k, v in self.metrics.items()}

        return {'configuration': json_serializable_configs, 'metrics': json_serializable_metrics}

    def _shorthand_repr(self):
        """
        purpose: create a concise string representation of the Solution architecture and hyperparameters
        params: None
        output: string describing model configurations in brevity
        """
        layer_order_str = ' → '.join([name for name in self.configuration['layer_names']])
        loss_func_str = self.configuration['loss_function']
        loss_func_dict = {
            'categorical_crossentropy': 'CCE',
            'categorical_focal_crossentropy': 'CFCE',
            'kl_divergence': 'KL'
        }
        loss_func_str = loss_func_dict[loss_func_str]
        optimizer_str = self.configuration['optimizer']
        solution_str = f"I → {layer_order_str} → O with {loss_func_str} • {optimizer_str}"
        return solution_str


    def __repr__(self):
        """
        purpose: create a verbose string representation of the Solution architecture and hyperparameters
        params: None
        output: string describing model configurations in totality
        """
        layer_order_str = ' → '.join([name for name in self.configuration['layer_names']])
        loss_func_str = self.configuration['loss_function']
        optimizer_str = self.configuration['optimizer']
        epochs_str = self.configuration['epochs']
        batch_size_str = self.configuration['batch_size']
        solution_str = f"I → {layer_order_str} → O with {loss_func_str} loss • {optimizer_str} optimizer • {epochs_str} epochs • {batch_size_str} batch size"

        return solution_str
