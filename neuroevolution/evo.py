"""
@authors: John Rachlin and Ananda Francis
@file: evo_v5.py: An evolutionary computing framework (version 5) adapted for neural architecture search.
NOTE: AI Usage to support debugging for parallelization code adaptation
"""

import random as rnd
import copy
from functools import reduce
import pickle
import time
import os
import json
import uuid
from solution import Solution
from mutators import create_layer


class Environment:

    # Store all solutions generated and versions of Pareto set
    ARCHIVE_FILE = './outputs/all_solutions.jsonl'
    EVO_FINAL_PARETO_FILE = './outputs/evo_final_pareto.dat'
    FINAL_VALIDATED_FILE = './outputs/evo_final_pareto_validated.dat'
    HISTORICAL_VALIDATED_FILE = './outputs/pareto_historical_validated.dat'


    def __init__(self):
        """ Population constructor """
        self.pop = {} # The solution population eval -> solution
        self.fitness = {} # Registered fitness functions: name -> objective function
        self.agents = {}  # Registered agents:  name -> (operator, num_solutions_input)
        self.data = None # Store the dataset (train/test/val)
        self.class_count = None # Store the number of classes
        self.feature_count = None

        # Clear previous files for new run
        for file_path in [self.ARCHIVE_FILE, self.EVO_FINAL_PARETO_FILE,
                         self.FINAL_VALIDATED_FILE, self.HISTORICAL_VALIDATED_FILE]:
            if os.path.exists(file_path):
                os.remove(file_path)

    def size(self):
        """ The size of the current population """
        return len(self.pop)

    def add_fitness_criteria(self, name, f):
        """ Register a fitness criterion (objective) with the
        environment. Any solution added to the environment is scored
        according to this objective """
        self.fitness[name] = f

    def add_agent(self, name, op):
        """ Register a named agent with the population.
        The operator (op) function defines what the agent does.
        k defines the number of solutions the agent operates on. """
        self.agents[name] = op

    def add_dataset(self, data, class_count, feature_shape):
        """ Add a dataset to the environment """
        self.data = data
        self.class_count = class_count
        self.feature_shape = feature_shape


    def get_random_solution(self):
        """ Pick random solution from the population """

        if self.size() == 0: # No solutions in population
            # create random configuration
            hidden_layer_count = rnd.randint(2, 4)
            hidden_layers, layer_names, specifications, outputs = [], [], [], []
            input_size = self.feature_shape[1]
            activations = [
                'celu', 'elu', 'gelu', 'hard_sigmoid', 'hard_shrink', 'hard_tanh', 'hard_silu',
                'leaky_relu', 'linear', 'mish', 'relu', 'selu', 'silu',
                'sigmoid', 'softmax', 'softplus', 'softsign', 'soft_shrink', 'swish', 'tanh',
                'tanh_shrink'
            ]
            rnn_archs = ['LSTM', 'SimpleRNN', 'GRU']
            for _ in range(hidden_layer_count):

                # randomize activation function and units
                activation = rnd.choice(activations)
                recurrent_activation = rnd.choice(activations)
                units = rnd.randint(8, 48)
                random_specs = {
                    'activation': activation,
                    'recurrent_activation': recurrent_activation,
                    'units': units
                }

                # create hidden layers
                if _ == hidden_layer_count - 1:

                    # create last hidden layer
                    last_hidden_layer, name, specs, output_size = create_layer(input_size, rnn_archs, last_layer=True, specs=random_specs)

                    # add last hidden layer to list of hidden layers
                    hidden_layers.append(last_hidden_layer)
                    layer_names.append(name)
                    specifications.append(specs)
                    outputs.append(output_size)

                else:
                    # intialize models with only recurrent layers
                    layer, name, specs, output_size = create_layer(input_size, rnn_archs, last_layer=False, specs=random_specs)
                    hidden_layers.append(layer)
                    layer_names.append(name)
                    specifications.append(specs)
                    outputs.append(output_size)
                    input_size = output_size

            configuration = {

                # architecture specifications
                'hidden_layer_count': hidden_layer_count,
                'hidden_layers': hidden_layers,
                'layer_names': layer_names,
                'layer_specifications': specifications,
                'neurons_per_layer': outputs,

                # hyperparameters
                'loss_function': rnd.choice(['categorical_crossentropy', 'categorical_focal_crossentropy', 'kl_divergence']),
                'optimizer': rnd.choice([
                    'adamax', 'adadelta','ftrl', 'lamb',  'nadam', 'rmsprop',
                    'sgd', 'adagrad',  'lion',  'adamw', 'adafactor', 'adam'
                ]),

                'epochs': rnd.randint(3,32),
                'batch_size': rnd.randint(32, 512),

                # input data specifications
                'input_size': input_size,
                'output_size': self.class_count,
                'feature_shape': self.feature_shape,
                'class_count': self.class_count,
                'labels_inorder': self.data['labels_inorder'],

                # genetic information
                'id': uuid.uuid4(),
                'parent_id': 'start',
                'mutator': 'randomization'
            }

            sol = Solution(configuration)
            sol.develop_model(self.data)

            return sol

        else:
            popvals = tuple(self.pop.values())
            return copy.deepcopy(rnd.choice(popvals))

    def _generate_config_from_agent(self, name):
        """
        purpose: generate a configuration dictionary from an agent without training.
        name: name of mutation agent used to create new solution
        output: configuration dictionary for newly create candidate solution
        """
        # save original develop_model method
        original_develop = Solution.develop_model

        # skip training
        def no_op_develop(instance, data):
            pass

        # temporarily replace develop_model
        Solution.develop_model = no_op_develop

        try:
            op = self.agents[name]
            if not 'crossover' in name:
                random_solution = self.get_random_solution()

                # call mutator to create solution but develop_model won't train
                new_solution = op(random_solution, self.data)
                config = new_solution.configuration.copy()
                return config
            else:
                sol1 = self.get_random_solution()
                sol2 = self.get_random_solution()
                if sol1.configuration['id'] == sol2.configuration['id']:
                    agent_names = list(self.agents.keys())
                    pick = rnd.choice(agent_names)
                    return self._generate_config_from_agent(pick)
                else:
                    new_solution = op(sol1, sol2, self.data)
                    return new_solution.configuration.copy()
        except Exception as e:
            print(f"Error generating config from agent {name}: {e}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            # restore original develop_model
            Solution.develop_model = original_develop

    @profile
    def run_agent(self, name):
        """ Invoke an agent against the population (legacy method) """
        op = self.agents[name]
        if not 'crossover' in name:
            random_solution = self.get_random_solution()
            new_solution = op(random_solution, self.data)
            self.add_solution(new_solution)

        # randomly select two DIFFERENT solutions from the population
        else:
            sol1 = self.get_random_solution()
            sol2 = self.get_random_solution()
            if sol1.configuration['id'] == sol2.configuration['id']:
                agent_names = list(self.agents.keys())
                pick = rnd.choice(agent_names)
                self.run_agent(pick)
            else:
                new_solution = op(sol1, sol2, self.data)
                self.add_solution(new_solution)

    def run_agents_parallel(self, num_solutions=10):
        """
        purpose: generate and train multiple solutions in parallel per evolution round.
        params:
            num_solutions: Number of solutions to generate and train in this round
        output: list of trained Solution objects
        """
        agent_names = list(self.agents.keys())
        configurations = []

        # generate configurations from random agents
        for _ in range(num_solutions):
            pick = rnd.choice(agent_names)
            config = self._generate_config_from_agent(pick)
            if config is not None:
                configurations.append(config)

        if len(configurations) == 0:
            return []

        # train all configurations in parallel
        trained_solutions = train_solutions_parallel(configurations, self.data, max_workers=None, use_gpu=True)

        # add all trained solutions to population
        for sol in trained_solutions:
            if sol is not None:
                self.add_solution(sol)

        return trained_solutions

    @staticmethod
    def _archive_solution(sol):
        """
        purpose: saves a single solution to the archive file using JSON Lines
        params:
          sol: trained and evaluated Solution object
        output:
        """
        # get Solution dictionary
        sol_dict = sol.to_dict()

        # open the file in append mode ('a')
        with open(Environment.ARCHIVE_FILE, 'a') as f:
            json_line = json.dumps(sol_dict)
            f.write(json_line + '\n')

    def add_solution(self, sol):
        """ Add a solution to the population and archive it. """
        eval = tuple([(name, f(sol)) for name, f in self.fitness.items()])
        self.pop[eval] = sol
        Environment._archive_solution(sol) # archive solution for global tracking


    @profile
    def evolve(self, n=1, dom=100, viol=1000, status=1000, sync=1000, time_limit=None, reset=False, historical_pareto=False, solutions_per_generation=10):
        """ Run n random agents (default=1)
        dom defines how often we remove dominated (unfit) solutions
        status defines how often we display the current population

        n = # of evolution rounds (generations)
        dom = no. of generations to remove dominated solutions
        viol = no. of generations for removing solutions that violate user-defined upper limits
        status = no. of generations for display the current population
        sync = no. of generations for merging results with solutions.dat (for parallel invocation)
        time_limit = the evolution time limit (seconds).  Evolve function stops when limit reached
        historical_pareto = calculating the historical pareto optimal solutions (takes long to run)
        solutions_per_generation = number of solutions to generate and train in parallel per round (default=10)
        """

        # Initialize solutions file
        if reset and os.path.exists('drive/MyDrive/outputs/solutions.dat'):
            os.remove('drive/MyDrive/outputs/solutions.dat')

        # Initialize user constraints
        if reset or not os.path.exists('drive/MyDrive/outputs/constraints.json'):
            with open('drive/MyDrive/outputs/constraints.json', 'w') as f:
                json.dump({name:1 for name in self.fitness}, f, indent=4)

        start = time.time_ns()
        elapsed = (time.time_ns() - start) / 10**9
        agent_names = list(self.agents.keys())

        i = 0

        while i < n and self.size() > 0 and (time_limit is None or elapsed < time_limit):
            print('\n\n', f'ROUND {i} IN EVOLUTION with {self.size()} SOLUTIONS', '\n')
            print(f'Generating and training {solutions_per_generation} solutions in parallel...\n')

            # Generate and train multiple solutions in parallel
            trained_solutions = self.run_agents_parallel(num_solutions=solutions_per_generation)
            print(f'✓ Generated {len(trained_solutions)} solutions in this round\n')

            if i % sync == 0:
                try:
                    # Merge saved solutions into population
                    with open('drive/MyDrive/outputs/solutions.dat', 'rb') as file:
                        loaded = pickle.load(file)
                        for eval, sol in loaded.items():
                            self.pop[eval] = sol
                except Exception as e:
                    print(e)

                # Remove the dominated solutions
                self.remove_dominated()

                # Resave the non-dominated solutions
                with open('drive/MyDrive/outputs/solutions.dat', 'wb') as file:
                    pickle.dump(self.pop, file)

            if i % dom == 0:
                print(f'currently have: {len(self.pop)} solutions')
                print('removing dominated solutions')
                self.remove_dominated()
                print(f'now have: {len(self.pop)} solutions')

            if i % viol == 0:
                print(f'currently have: {len(self.pop)} solutions')
                print('removing constraint violating solutions')
                self.remove_constraint_violators()
                print(f'now have: {len(self.pop)} solutions')

            if i % status == 0:
                print(f'currently have: {len(self.pop)} solutions')
                print('removing dominated solutions')
                self.remove_dominated()
                print(f'now have: {len(self.pop)} solutions')

                print(self)
                print("Iteration          :", i)
                print("Population size    :", self.size())
                print("Elapsed Time (Sec) :", elapsed)
                if elapsed > 0:
                    total_solutions = i * solutions_per_generation
                    print(f"Total Solutions    : {total_solutions}")
                    print(f"Solutions per Sec  : {total_solutions / elapsed:.2f}")
                print("\n\n\n\n")

            i += 1
            elapsed = (time.time_ns() - start) / 10**9

        # Clean up the population
        print("Total elapsed time (sec): ", round(elapsed,4))

        # Save Pareto Set 1: Final Evolutionary Pareto Set
        self.remove_dominated()
        with open(self.EVO_FINAL_PARETO_FILE, 'wb') as file:
            pickle.dump(self.pop, file)
        print(f"Saved Final Pareto Set Post-Evolution to: {self.EVO_FINAL_PARETO_FILE}")
        print(f"Set Size: {len(self.pop)}")

        # ensure validation runs AFTER evolution is complete
        print("\nEvolution complete. Starting validation process.\n\n")
        self.create_validation_pareto_front()


    def create_validation_pareto_front(self):
        """
        purpose: create final Pareto front of evolutionary solutions re-evaluated on validation data
        params: None
        output: None, writes .dat file to working directory
        """
        print(f"Validating {len(self.pop)} solutions from final evolutionary set...")

        validated_solutions = {}
        for eval, sol in self.pop.items():

            # validate on validation data - this should NOT overwrite training metrics
            sol.validate_model(self.data)

            # create new evaluation using validation metrics
            new_eval = tuple([(name, f(sol)) for name, f in self.fitness.items()])
            validated_solutions[new_eval] = sol

        # redo non-domination filtering using VALIDATION metrics
        self.pop = validated_solutions
        self.remove_dominated()

        # save validated pareto set
        with open(self.FINAL_VALIDATED_FILE, 'wb') as file:
            pickle.dump(self.pop, file)
        print(f"Saved Evolutionary Valid Pareto Set 1 to: {self.FINAL_VALIDATED_FILE}")
        print(f"Set size: {len(self.pop)}", "\n\n\n\n")



    @staticmethod
    def _dominates(p, q):
        """ p = evaluation of solution: ((obj1, score1), (obj2, score2), ... )"""
        pscores = [score for _,score in p]
        qscores = [score for _,score in q]
        score_diffs = list(map(lambda x,y: y-x, pscores, qscores))
        min_diff = min(score_diffs)
        max_diff = max(score_diffs)
        return min_diff >= 0.0 and max_diff > 0.0


    @staticmethod
    def _reduce_nds(S, p):
        return S - {q for q in S if Environment._dominates(p,q)}

    @profile
    def remove_dominated(self):
        """ Remove dominated solutions """
        nds = reduce(Environment._reduce_nds, self.pop.keys(), self.pop.keys())
        self.pop = {k:self.pop[k] for k in nds}

    @staticmethod
    def _reduce_viol(S, T):
        objective, max_value = T
        return S - {q for q in S if dict(q)[objective] >= max_value}

    @profile
    def remove_constraint_violators(self):
        """ Remove solutions whose objective values exceed one or
        more user-defined constraints as listed in constraints.json """

        # read the latest constraints file into a dictionary
        with open('drive/MyDrive/outputs/constraints.json', 'r') as f:
            limits = json.load(f)

        # determine non-violators and update population
        nonviol = reduce(Environment._reduce_viol, limits.items(), self.pop.keys())
        self.pop = {k:self.pop[k] for k in nonviol}


    def summarize(self, with_details=False, source=""):
        header = ",".join(self.fitness.keys())
        if source != "":
            header = "groupname,"+header
        print(header)

        for eval in self.pop:
            vals = ",".join([str(score) for _,score in eval])
            if source != "":
                vals = source + "," + vals
                print(vals)

        if with_details:
            counter = 0
            for eval, sol in self.pop.items():
                counter += 1
                print(f"\n\nSOLUTION {counter}")
                for objective, score in eval:
                    print(f"{objective:15}: {score}")
                print(str(sol))
                #print(pd.DataFrame(sol))

    def __str__(self):
        """ Output the solutions in the population """
        rslt = ""
        for eval,sol in self.pop.items():
            # round scores to 3 decimal places for readability
            rounded = {k: round(v, 3) for k, v in dict(eval).items()}
            rslt += str(rounded)+"\n" # +str(sol)+"\n"

        return rslt

