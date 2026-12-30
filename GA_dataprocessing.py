# The Georgia project on https://github.com/KatherineMossDeveloper/The-Georgia-Project/tree/main
# GA_dataprocessing.py
#
# class DataPreprocessor
#     def setup_data(self):
#     def classifications_processing(self, feature_model, image_folder, file_type=".png", mod=1)
#             loop through image files, get confidence %, create tooltips.
#     def featurevector_processing(self, num_clusters=4)
#             extract features for each image in the folder, perform PCA to
#             reduce these vectors to 2D, then do kmeans on them.
#     def save_all_to_database(self)
#     def save_all_to_json(self):
#     def save_fdg_to_json(self, num_neighbors=5)
#     def extract_features(feature_model, img_path)
#     def add_note(self, file_path, note)
#
# This code will pull png files from a folder and do inference on each one, reporting the
# classification and confidence to the output window.  The prediction logic below assumes
# a binary classification, where the CEX images are in folder '0' and PG are in folder '1'.
# By convention, '1' is the positive class in binary classification, meaning the class that
# the feature_model is trained to predict.
#
# Note that the feature_model in GAmodel is ResNet101, but the preprocess_input is from resnet50
# because the pre-processing is identical, and keras did not create one for the resnet101.
#
# To do.
# (nothing)
# #############################################################################################
import os
import numpy as np
import cv2
import traceback
import json
import uuid

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from skimage.measure import shannon_entropy
from sklearn.neighbors import NearestNeighbors

from tensorflow.keras.models import load_model
from tensorflow.keras.models import Model
from GAutility import load_and_preprocess_image, get_plot_color_objects
from GA_weaviatedatabase import WeaviateDatabaseClass


class DataProcessor:
    def __init__(self, image_folder, weights_file,
                 file_type=".png", mod=1):
        self.classifier_model = None
        self.feature_model = None
        self.image_folder = image_folder
        self.weights_file = weights_file
        self.file_type = file_type
        self.mod = mod
        self.file_paths = []              # full path of image file.
        self.file_names = []              # name of image file.
        self.dict_file_names = {}         # used?
        self.dict_class_labels = {}       # classification model's label
        self.dict_confidence = {}         # classification model's confidence %
        self.dict_entropy = {}            # entropy of each image file
        self.dict_png_timestamp = {}      # timestamp in the image file headers
        self.dict_pca_coord = {}          # pca x,y coordinates
        self.dict_kmeans_labels = {}      # kmeans cluster numbers.
        self.dict_feature_vector = {}     # dictionary for feature vectors
        self.tooltips = []
        self.features = []
        self.colors = []
        self.legend_entries = []
        self.analysis_vector_array = []
        self.normalized_files = []
        self.centroids_kmeans = []
        self.weaviate_instance = None
        self.pca = None
        self.client_connection = None

    def setup_data(self):

        try:
            # The database.
            # -instantiate the weaviate class in GA_weaviatedatabase.py,
            # -try to connect; see if it is up and running.
            self.weaviate_instance = WeaviateDatabaseClass(class_name="CrystalImage",
                                                           class_description="OpenCrystalData vectors w/metadata",
                                                           class_vectorizer="none")
            print(f'connected? {self.weaviate_instance.weaviate_connected}')

            # Load the trained classification feature_model.
            # This feature_model serves three things:
            # - image classifications and confidence scores.
            # - feature vector extraction for Weaviate, PCA and K-Means.
            # - LayerCAM generation (used in GA_camoverlays.py).
            self.classifier_model = load_model(self.weights_file)
            self.classifications_processing()

            # The feature feature_model.
            # - extracts feature vectors, so it supports Weaviate, PCA and K-Means.
            # - the pooling layer takes the 7x7x2048 layers and returns a 2048 vector, which is
            # - a kind of fingerprint of the image, rather than visually representing the image.
            self.feature_model = Model(inputs=self.classifier_model.input,
                                       outputs=self.classifier_model.get_layer("global_average_pooling2d").output)
            self.featurevector_processing(num_clusters=4)

            # save the classification and feature model data to Weaviate database.
            self.save_all_to_database()

            # save the same data to JSON files locally.
            self.save_all_to_json()

            # create and save nearest neighbor data to JSON files locally.
            self.save_fdg_to_json()

        except Exception as e:
            print(f"An error occurred in DataPreprocessor.setup_data: {e}")

    def classifications_processing(self):
        counter = 0

        try:
            # Loop through the folder, load each image file, get the
            # confidence factor, calculate the class, entropy, and
            # fetch the png file header timestamp.
            # Create a tooltip for each image.
            print(f'Starting DataPreprocessor.classifications_processing.')

            for filename in sorted(os.listdir(self.image_folder)):
                counter = counter + 1

                if filename.endswith(self.file_type) and counter % self.mod == 0:
                    file_path = os.path.join(self.image_folder, filename)
                    self.file_paths.append(file_path)
                    self.file_names.append(filename)
                    # self.dict_file_names[filename] = filename

                    # Load and preprocess the image
                    img_array = load_and_preprocess_image(file_path)

                    # Perform inference on the image
                    prediction = self.classifier_model.predict(img_array, verbose=0 )

                    # Get the confidence and save it to an array for later.
                    confidence = prediction[0][0]

                    # Create confidence percentage
                    confidence_percent = int(round(confidence * 100))
                    confidence_percent = confidence_percent if confidence_percent >= 50 else (100 - confidence_percent)
                    self.dict_confidence[filename] = round(float(confidence), 6)

                    # Assign the class label with threshold 0.5 for PG.
                    class_label = 'PG' if confidence >= 0.5 else 'CEX'  # PG if prob >= 0.5, else CEX
                    self.dict_class_labels[filename] = class_label

                    # calculate entropy.
                    image_entropy = calculate_entropy(file_path)
                    self.dict_entropy[filename] = round(float(image_entropy), 6)

                    # get timestamp in image file header
                    self.dict_png_timestamp[filename] = get_png_timestamp(file_path)

                    # create tooltip list
                    short_name = os.path.basename(filename)
                    tip = f'{short_name} ({confidence_percent}% that this is {class_label}.)'
                    self.tooltips.append(tip)

        except Exception as e:
            print(f"An error occurred in DataPreprocessor.classifications_processing: {e}")

        print(f'counter {counter}')

        return

    # Function to perform K-Means clustering
    def featurevector_processing(self, num_clusters=4):

        try:

            # Extract features for each image in the folder, perform PCA to
            # reduce them to 2D, then do kmeans on them.
            # If the weaviate database is available, put vectors there.
            print(f'Starting featurevector_processing with {len(self.file_paths)} files.')

            for i, filename in enumerate(self.file_names):
                if filename.endswith('.png'):
                    # img_path = os.path.join(self.image_folder, filename)
                    feature_vector_PCAKmeans, feature_vector_db = self.extract_features(self.feature_model,
                                                                                        self.file_paths[i])
                    # pulling 'CEX' or 'PG ' from the image file name.
                    self.dict_class_labels[filename] = os.path.basename(filename)[:3]

                    # store the analysis vector for PCA and Kmeans later.
                    self.analysis_vector_array.append(feature_vector_PCAKmeans)

                    # store the database vector & put it in Weaviate later.
                    self.dict_feature_vector[filename] = feature_vector_db

            # Convert features list to numpy array
            features_array = np.array(self.analysis_vector_array)

            # Reduce dimensionality.
            self.pca: PCA = PCA(n_components=2)
            self.analysis_vector_array = self.pca.fit_transform(features_array)

            print("Starting print of image data collected.")
            for i, filename in enumerate(self.file_names):
                self.dict_pca_coord[filename] = {
                    "kmeans_pca_x": round(float(self.analysis_vector_array[i, 0]),6),
                    "kmeans_pca_y": round(float(self.analysis_vector_array[i, 1]),6)
                }
                print(f"\nFile:        {filename}"
                      f"\nClass:       {self.dict_class_labels[filename]}"
                      f"\nConfidence:  {self.dict_confidence[filename]:.4%}"
                      f"\nEntropy:     {self.dict_entropy[filename]:.6f}"
                      f"\nTimestamp:   {self.dict_png_timestamp[filename]}"
                      f"\nPCA x:       {self.dict_pca_coord[filename]['kmeans_pca_x']:.6f}"
                      f"\nPCA y:       {self.dict_pca_coord[filename]['kmeans_pca_y']:.6f}")

            # Apply K-Means clustering
            sklearn_kmeans_clustering: KMeans = KMeans(n_clusters=num_clusters, random_state=42,
                                                       n_init=10, max_iter=10000)
            sklearn_kmeans_clustering.fit(self.analysis_vector_array)

            # Get cluster labels ([2 0 3 0....)
            kmeans_labels = sklearn_kmeans_clustering.labels_
            for i, filename in enumerate(self.file_names):
                self.dict_kmeans_labels[filename] = int(kmeans_labels[i])
                print(self.dict_kmeans_labels[filename])

            # Get centroids coordinates.
            self.centroids_kmeans = sklearn_kmeans_clustering.cluster_centers_
            # create a list of colors for each dot in the plot and each legend entry, in hex
            self.colors, self.legend_entries = get_plot_color_objects(kmeans_labels, num_clusters)

        except Exception as e:
            print(f"An error occurred in featurevector_processing: {e}")
            traceback.print_exc() # get line number of the problem.

        return

    def save_all_to_database(self):

        try:
            print(f'Starting GA_dataprocessing.py with {len(self.file_paths)} files.')

            if self.weaviate_instance.weaviate_connected:
                self.weaviate_instance.weaviate_delete_and_create_schema()
                for filename in self.file_names:
                    self.weaviate_instance.weaviate_add_record(filename=filename,
                                                               image_vector=self.dict_feature_vector[filename],
                                                               class_label=self.dict_class_labels[filename],
                                                               confidence_factor=self.dict_confidence[filename],
                                                               image_entropy=self.dict_entropy[filename],
                                                               png_timestamp=self.dict_png_timestamp[filename],
                                                               pca_x=self.dict_pca_coord[filename]['kmeans_pca_x'],
                                                               pca_y=self.dict_pca_coord[filename]['kmeans_pca_y'],
                                                               kmeans_group=self.dict_kmeans_labels[filename])

        except Exception as e:
            print(f"An error occurred in GA_dataprocessing.save_all_to_database: {e}")

        return

    def save_all_to_json(self):

        try:
            json_file_path = os.path.join(self.image_folder, "crystals.json")
            print(f"Writing JSON data for {len(self.file_names)} images to {json_file_path}.")

            # create a record for each image.
            json_records = []
            for filename in self.file_names:
                image_properties = {
                    "image_id": filename,
                    "class_label": self.dict_class_labels[filename].strip(),
                    "confidence": self.dict_confidence[filename],
                    "image_entropy": self.dict_entropy[filename],
                    "png_timestamp": self.dict_png_timestamp[filename],
                    "id": str(uuid.uuid4()),
                    "pca_x": self.dict_pca_coord[filename]['kmeans_pca_x'],
                    "pca_y": self.dict_pca_coord[filename]['kmeans_pca_y'],
                    "kmeans_group": self.dict_kmeans_labels[filename]
                }
                json_records.append(image_properties)

            # write all to a JSON file.
            with open(json_file_path, "w", encoding="utf-8") as f:
                json.dump(json_records, f, indent=2)

            print(f"Successfully created JSON file: {json_file_path}")
            return True

        except Exception as e:
            print(f"An error occurred in save_all_to_json: {e}")
            return False

    def save_fdg_to_json(self, num_neighbors=5):

        try:
            print("Starting FDG JSON file generation.")
            fdg_nodes = []
            fdg_links = []
            dict_nodes = {}

            if not self.file_names:
                return False

            # step 1. Load crystals.json to reuse the UUIDs.
            json_file_path = os.path.join(self.image_folder, "crystals.json")
            with open(json_file_path, "r", encoding="utf-8") as f:
                crystals = json.load(f)

            dict_ids = {
                record["image_id"]: record["id"]
                for record in crystals
            }

            # step 2. Create the FDG nodes.
            for filename in self.file_names:
                node = {
                    "id": dict_ids[filename],
                    "image_id": filename,
                    "cluster": int(self.dict_kmeans_labels[filename])
                }
                fdg_nodes.append(node)
                dict_nodes[filename] = node

            # step 3. Assemble the feature vectors.
            features_array = np.array([
                self.dict_feature_vector[filename]
                for filename in self.file_names
            ])

            # step 4. Calculate nearest neighbors.
            nearest_neighbors = NearestNeighbors(
                n_neighbors=min(
                    num_neighbors + 1, len(self.file_names)
                ),
                metric="cosine",
                algorithm="brute"
            )
            nearest_neighbors.fit(features_array)
            distances, indices = nearest_neighbors.kneighbors(
                features_array
            )

            # step 5. Create the FDG links.
            for i, filename in enumerate(self.file_names):
                neighbor_count = 0
                for j, neighbor_index in enumerate(indices[i]):
                    # Do not link an image to itself.
                    if i == neighbor_index:
                        continue

                    neighbor_filename = self.file_names[neighbor_index]
                    distance = float(distances[i, j])
                    weight = 1.0 / max(distance, 1e-8)

                    link = {
                        "source": {
                            **dict_nodes[filename],
                            "isCenter": False
                        },
                        "target": {
                            **dict_nodes[neighbor_filename],
                            "isCenter": False
                        },
                        "distance": round(distance, 8),
                        "weight": round(weight, 6)
                    }

                    fdg_links.append(link)
                    neighbor_count += 1
                    if neighbor_count == num_neighbors:
                        break

            # step 6. Write the nodes file.
            with open(
                    os.path.join(self.image_folder, "fdg_nodes.json"),
                    "w", encoding="utf-8"
            ) as f:
                json.dump(fdg_nodes, f, indent=2)

            # step 7. Write the links file.
            with open(
                    os.path.join(self.image_folder, "fdg_links.json"),
                    "w", encoding="utf-8"
            ) as f:
                json.dump(fdg_links, f, indent=2)

            print(f"FDG nodes created: {len(fdg_nodes)}")
            print(f"FDG links created: {len(fdg_links)}")

            return True

        except Exception as e:
            print(f"An error occurred in save_fdg_to_json: {e}")
            return False

    # Function to extract features from the image using the pre-trained feature_model
    @staticmethod
    def extract_features(feature_model, img_path):

        feature_vector_PCAKmeans = []
        feature_vector_db = []

        try:
            # Load and preprocess the image
            # Apply ResNet-specific preprocessing.  Scaling & mean sub. can make training faster and more stable.
            # scaling:  rescaled from the [0, 255] range (default for 8-bit RGB images) to the range [-1, 1].
            # mean subtraction:  subtract ImageNet average color values.  red, 123.68; green, 116.779; blue, 103.939.
            # For more, see https://www.tensorflow.org/api_docs/python/tf/keras/applications/resnet/preprocess_input
            img_array = load_and_preprocess_image(img_path)
            # Create a vector of features (patterns, textures) using the pre-trained ResNet50 feature_model
            features = feature_model.predict(img_array)
            # Convert the features to a python list of float 32 values for storage in Weaviate.
            feature_vector_db = features.flatten().astype(np.float32).tolist()
            # NumPy array for PCA & K-means
            feature_vector_PCAKmeans = features.flatten()

        except Exception as e:
            print(f"An error occurred in GA_dataprocessing.extract_features: {e}")

        return feature_vector_PCAKmeans, feature_vector_db


def add_note(file_path, note):

    try:
        # read the file and give it a legend.
        # note that this code assumes that the file was saved to disk already.
        with open(file_path, 'r', encoding='utf-8') as file:
            html = file.read()

        note_html = f"""
           <div style="
            position: absolute;
            top: 100px; right: 20px;
            background: #f0f0f0;
            padding: 10px;
            border: 1px solid #767676;
            border-radius: 4px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.1);
            font-family: system-ui, sans-serif;
            font-size: 13px;  /* optional: match button font size */
          ">
          {note}<br><br>                    

          For more on D3Blocks, click <a href="https://github.com/d3blocks/d3blocks">D3Blocks</a>.<br>
          For more on OpenCrystalData, click <a href="https://www.kaggle.com/datasets/opencrystaldata/cephalexin-reactive-crystallization?resource=download" target="_blank">OpenCrystalData</a>.<br>
          For more on the Georgia Project, click <a href="https://github.com/KatherineMossDeveloper/The-Georgia-Project">Georgia Project</a>.<br>
        </div>
        """

        html = html.replace('</body>', f'{note_html}\n</body>')

        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(html)
        print(f' added the note :  {note} to {file_path}')

    except Exception as e:
        print(f"Error thrown in GA_dataprocessing.addnote:  {e}")
        return False


def calculate_entropy(image):

    entropy = 0.0
    try:
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        entropy = float(shannon_entropy(img))

    except Exception as e:
        print(f"Error thrown in GA_dataprocessing.calculate_entropy:  {e}")

    return entropy


def get_png_timestamp(png_file):

    try:
        with open(png_file, 'rb') as f:
            # Verify PNG signature.
            if f.read(8) != b'\x89PNG\r\n\x1a\n':
                return ""

            while True:
                # Read chunk length and type.
                length_bytes = f.read(4)
                if len(length_bytes) != 4:
                    return ""

                length = int.from_bytes(length_bytes, 'big')
                chunk_type = f.read(4)

                # Extract timestamp.
                if chunk_type == b'tIME':
                    data = f.read(7)
                    if len(data) != 7:
                        return ""

                    year = int.from_bytes(data[0:2], 'big')
                    month, day, hour, minute, second = data[2:]
                    timestamp = f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{second:02d}"
                    print(timestamp)
                    return timestamp

                # End of PNG file.
                if chunk_type == b'IEND':
                    return ""

                # Skip chunk data and its four-byte CRC.
                f.seek(length + 4, 1)

    except OSError as e:
        print(f"Error thrown in GA_dataprocessing.get_png_timestamp:  {e}")
        return ""
