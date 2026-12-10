# The Georgia project on https://github.com/KatherineMossDeveloper/The-Georgia-Project/tree/main
# GAmodelNEW.py
#
# This file, GAmodel.py, gathers datasets, trains, and calls for analysis.
#
# class ModelTrainer
#    def preliminaries(self)
#    def train(self)
#    def def create_model(self):(self)
#    def report(self, feature_model, test_generator, metrics_logger_callback)
#    def run(self)
#
# GAmain instantiates the class ModelTrainer, which calls preliminaries function.
# GAmain then calls the class's run function.
# The run function determine whether a CPU or GPU will be used.
# The run function then calls train function.
# The train function calls GAutility to set up the data objects.
# The train function calls create_model to create the feature_model and load weights.
# The train function calls report after training to create files for the metrics.
#
# To do.
# (nothing)
# #############################################################################################
import numpy as np
import tensorflow as tf

from GAutility import print_model_details, get_model
from GAdata import DataObjectGeneration
from GAanalysis import AnalysisRunner
from GAcallbacks import (standard_early_stopping, ClassWiseMetricsCallback,
                         MetricsLoggerCallback, CustomEarlyStoppingF1Callback)


class ModelTrainer:

    def __init__(self, initial_weights, builtin="n", use_cpu_only=True, epochs_total=10,
                 train_dir="", val_dir="", test_dir="", deliverables_dir="unspecified",
                 batch=64, images=(224, 224), seed=42, learning=1E-2,
                 study_name="StudyNameNotSpecified", prefix=""):
        self.weights = initial_weights
        self.builtin_weights = builtin
        self.use_cpu = use_cpu_only
        self.epochs = epochs_total
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.deliverables_dir = deliverables_dir
        self.batch = batch
        self.target_size = images
        self.seed = seed
        self.learning_rate = learning
        self.study_name = study_name
        self.prefixed_letters = prefix
        self.preliminaries()

    def preliminaries(self):
        tf.random.set_seed(self.seed)
        np.random.seed(self.seed)
        print(f'*** This is study {self.study_name} ***')
        return

    def train(self):

        # create the data generators.
        train_generator, val_generator, test_generator = self.create_data_generators()

        # set up a ResNet101 feature_model.
        base_model, complete_model = get_model(self.weights)

        # make some of the ResNet101 feature_model's layers trainable.
        model = self.make_layers_trainable(complete_model)

        # set up the callbacks.
        (early_stopping_callback, class_wise_metrics_callback,
         custom_early_stopping_callback, metrics_logger_callback) = self.create_callbacks(val_generator)

        # configure a couple of things for the feature_model.
        model.compile(loss='binary_crossentropy', metrics=['accuracy'])
        print_model_details(model)

        # train the feature_model
        model.fit(
            train_generator,
            steps_per_epoch=train_generator.samples // self.batch,
            validation_data=val_generator,
            validation_steps=val_generator.samples // self.batch,
            epochs=self.epochs,
            callbacks=[early_stopping_callback, class_wise_metrics_callback,
                       custom_early_stopping_callback, metrics_logger_callback])

        # show how the feature_model performed.
        self.report(model, test_generator, metrics_logger_callback)

        return metrics_logger_callback

    def create_data_generators(self):

        # Load train, valid, and test data, define their ImageDataGenerators, create the image transforms for the images.
        data_generator = DataObjectGeneration(self.target_size, self.batch, self.seed)  # variables shared for the image objects.
        train_generator = data_generator.get_training_data(self.train_dir)              # prepare the training data.
        val_generator = data_generator.get_validation_data(self.val_dir)                # prepare the validation data.
        test_generator = data_generator.get_test_data(self.test_dir)                    # prepare the test data.

        return train_generator, val_generator, test_generator

    @staticmethod
    def make_layers_trainable(base_model):

        # Freeze the first layers; unfreeze the last 10%
        total_layers = len(base_model.layers)
        num_trainable = total_layers // 10

        for layer in base_model.layers[:total_layers - num_trainable]:
            layer.trainable = False
        for layer in base_model.layers[-num_trainable:]:
            layer.trainable = True
        print(f'The number of model layers that are now trainable ' f'{num_trainable}')

        return base_model

    def create_callbacks(self, val_generator):

        early_stopping_callback = standard_early_stopping
        class_wise_metrics_callback = ClassWiseMetricsCallback(val_generator=val_generator, batch_size=self.batch, report_frequency=1)
        custom_early_stopping_callback = CustomEarlyStoppingF1Callback(val_generator=val_generator, batch_size=self.batch, patience=0, f1_threshold=0.997)
        metrics_logger_callback = MetricsLoggerCallback()

        return (early_stopping_callback, class_wise_metrics_callback,
                custom_early_stopping_callback, metrics_logger_callback)

    def report(self, model, test_generator, metrics_logger_callback):

        print(f"Ending training.  Deliverables will be saved in {self.deliverables_dir}.")
        analysis = AnalysisRunner(name=self.study_name, prefix=self.prefixed_letters,
                                  folder=self.deliverables_dir, classes=['PG', 'CEX'])
        analysis.generate_deliverables(model, test_generator, metrics_logger_callback)

    def run(self):
        #  credit to Geeks for Geeks for this logic, copied here May 2025.
        #  For more, see their article "How to Run TensorFlow on CPU" here...
        #       https://www.geeksforgeeks.org/how-to-run-tensorflow-on-cpu/.
        #  scenario 1  use_cpu = true, and there is no GPU.
        #  scenario 2  use_cpu = true, even though there is a GPU.
        #  scenario 3  use_cpu = false, but there is no GPU.
        #  scenario 4  use_cpu = false, even though there is a GPU.

        # Check if a GPU is available
        gpu_devices = tf.config.list_physical_devices('GPU')

        if self.use_cpu or not gpu_devices:               # scenario 1, 2, and 3
            with tf.device('/CPU:0'):
                print("Tensorflow is using the CPU for training")
        else:                                             # scenario 4
            print(f"TensorFlow is using the following GPU(s): {gpu_devices}")

        logger = self.train()

        return logger
