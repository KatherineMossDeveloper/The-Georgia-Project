# The Georgia project on https://github.com/KatherineMossDeveloper/The-Georgia-Project/tree/main
# GA_weaviatedatabase.py
#
# class WeaviateDatabaseClass
#     def weaviate_connect(self)                                 weaviate-client version 3.24.2.
#     def weaviate_delete_and_create_schema(self)
#     def weaviate_add_record(self, filename, image_vector, class_label, confidence_factor,
#                             entropy, png_timestamp, pca_x, pca_y)
#     def weaviate_find_neighbors(self, image_vector, limit)     called by GA_similarityd3blocks.py
#     def weaviate_select_records(limit):                        called by GA_similarityd3blocks.py
#
# This code will connect with and maintain a weaviate database, if one is up and running.
#
# To do.
# (nothing)
# #############################################################################################
import weaviate
import uuid


class WeaviateDatabaseClass:

    def __init__(self,
                 class_name="CrystalImage",
                 class_description="A crystal image feature vector with metadata",
                 class_vectorizer="none"):
        self.weaviate_class_name = class_name
        self.weaviate_class_desc = class_description
        self.weaviate_class_vectorizer = class_vectorizer
        self.weaviate_connected = False
        self.client_connection = None
        self.weaviate_connect()

    def weaviate_connect(self):

        self.weaviate_connected = False

        try:
            # Connect to the local Weaviate server.
            self.client_connection = weaviate.Client(
                "http://localhost:8080"
            )

            # Check whether the server is ready.
            if self.client_connection.is_ready():
                self.weaviate_connected = True
                print("Weaviate is ready.")
                print(f"Weaviate client version: {weaviate.__version__}")
            else:
                print("Weaviate is not ready.")

        except Exception as e:
            print(f"Could not connect to Weaviate: {e}")

        return self.weaviate_connected

    def weaviate_delete_and_create_schema(self):

        try:
            # step 0.  connect to local Weaviate, if it is available.
            if self.weaviate_connect():

                # step 1.  delete schema.
                class_name = self.weaviate_class_name
                if self.client_connection.schema.exists(class_name):
                    self.client_connection.schema.delete_class(class_name)

                # step 2.  create new scheme.
                schema = {
                    "class": class_name,
                    "description": self.weaviate_class_desc,
                    "vectorizer": self.weaviate_class_vectorizer,
                    "properties": [
                        {"name": "image_id", "dataType": ["string"], "description": "The image file name or ID"},
                        {"name": "class_label", "dataType": ["string"], "description": "The image label."},
                        {"name": "confidence", "dataType": ["number"], "description": "Predicted confidence score."},
                        {"name": "image_entropy", "dataType": ["number"], "description": "The image entropy "},
                        {"name": "png_timestamp", "dataType": ["string"], "description": "The png timestamp "},
                        {"name": "pca_x", "dataType": ["number"], "description": "The PCA x coordinate "},
                        {"name": "pca_y", "dataType": ["number"], "description": "The PCA y coordinate "},
                        {"name": "kmeans_group", "dataType": ["number"], "description": "The K-means cluster group "}
                    ]
                }

                self.client_connection.schema.create_class(schema)
                print(f"Created class {class_name}")

                return True
            return False

        except Exception as e:
            print(f"Error thrown in GA_dataprocessing.weaviate_create_schema:  {e}")
            return False

    def weaviate_add_record(self, filename, class_label,
                            confidence_factor, image_entropy, png_timestamp,
                            pca_x, pca_y, kmeans_group, image_vector):

        try:
            if not self.weaviate_connect():
                print("No connection to the database.")
            else:
                # get a unique object identifier.
                object_id = str(uuid.uuid4())

                # prepare the image metadata and print it.
                image_properties = {
                    "image_id": filename,
                    "class_label": class_label,
                    "confidence": float(confidence_factor),
                    "image_entropy": image_entropy,
                    "png_timestamp": png_timestamp,
                    "pca_x": pca_x,
                    "pca_y": pca_y,
                    "kmeans_group": kmeans_group
                }
                for key, value in image_properties.items(): print(f"{key}: {type(value)}")

                # add the object to the database, passing the vector
                # separately from the metadata image properties.
                self.client_connection.data_object.create(
                    uuid=object_id,
                    class_name=self.weaviate_class_name,
                    data_object=image_properties,
                    vector=image_vector
                )
                print(f"Added record to Weaviate:  {filename}")

                return True

            return False

        except Exception as e:
            print(f"Error thrown in GA_dataprocessing.weaviate_add_record:  {e}")
            return False

    # called by GA_similarityd3blocks.py
    def weaviate_find_neighbors(self, image_vector, limit):

        try:
            # see if the server is ready
            if self.weaviate_connect():
                result = (
                    self.client_connection.query
                    .get(self.weaviate_class_name, ["image_id"])
                    .with_additional(["distance"])
                    .with_near_vector({"vector": image_vector})
                    .with_limit(limit)
                    .do()
                )

                # print("\nThese neighbors were found:")
                # for hit in result['data']['Get'][self.weaviate_class_name]:
                #    print(hit)

                return result['data']['Get'][self.weaviate_class_name]

        except Exception as e:
            print(f"Error thrown in GA_dataprocessing.weaviate_find_neighbors:  {e}")
            return False

    # called by GA_similarityd3blocks.py
    @staticmethod
    def weaviate_select_records(self, limit):

        # This will fetch records and print them.
        try:
            # See if the server is ready.
            if self.weaviate_connect():
                result = (
                    self.client_connection.query
                    .get(
                        self.weaviate_class_name,
                        [
                            "image_id",
                            "class_label",
                            "confidence",
                            "image_entropy",
                            "png_timestamp",
                            "pca_x",
                            "pca_y",
                            "kmeans_group"
                        ]
                    )
                    .with_additional(["id", "vector"])
                    .with_limit(limit)
                    .do()
                )

                return result

        except Exception as e:
            print(f"Error thrown in GA_dataprocessing.weaviate_select_records:  {e}")
            return False
