import os
# from dotenv import load_dotenv
from azure.cosmos import CosmosClient
import logging
 
# load_dotenv()
 
COSMOS_CONNECTION_STRING = os.getenv("AZURE_COSMOS_CONNECTION_STRING")
if not COSMOS_CONNECTION_STRING:
    logging.error(
        "AZURE_COSMOS_CONNECTION_STRING is not set in the environment variables."
    )
    raise ValueError("AZURE_COSMOS_CONNECTION_STRING not configured in environment")
 
 
class CosmosDBClient:
    _instance = None
    client = None
    database = None
    containers = {}
 
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(CosmosDBClient, cls).__new__(cls)
            cls._instance._initialize_client()
        return cls._instance
 
    def _initialize_client(self):
        try:
 
            self.client = CosmosClient.from_connection_string(COSMOS_CONNECTION_STRING)
 
            cosmos_db = os.getenv("AZURE_COSMOS_DATABASE", "doa-conversation-db")
 
            self.database = self.client.get_database_client(cosmos_db)
 
            database_properties = self.database.read()
            logging.info(
                f"Successfully connected to database: {database_properties['id']}"
            )
 
        except Exception as e:
            logging.error(f"Failed to initialize Cosmos DB client: {str(e)}")
            self.client = None
            self.database = None
            raise
 
    def get_container(self, container_name):
        if not self.client or not self.database:
            self._initialize_client()
 
        if not self.client or not self.database:
            raise RuntimeError(
                "Cosmos DB client not properly initialized. Check connection string and database settings."
            )
 
        if container_name in self.containers:
            return self.containers[container_name]
 
        container = self.database.get_container_client(container_name)
        self.containers[container_name] = container
        return container
    
cosmos_db_client = CosmosDBClient()