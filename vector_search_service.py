import json
import logging
import os
from typing import List, Dict, Any, Optional
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AISearchVectorQueryService:
    def __init__(self, 
                 search_service_name: Optional[str] = None,
                 search_api_key: Optional[str] = None,
                 azure_openai_api_key: Optional[str] = None,
                 azure_openai_endpoint: Optional[str] = None,
                 azure_openai_embedding_deployment: Optional[str] = None,
                 index_name: Optional[str] = None):
        
        # Azure Search config
        self.search_service_name = search_service_name or os.getenv('AZURE_SEARCH_SERVICE_NAME')
        self.search_api_key = search_api_key or os.getenv('AZURE_SEARCH_API_KEY')
        self.index_name = index_name or os.getenv('AZURE_SEARCH_INDEX_NAME', 'corporate_items_index')

        # Azure OpenAI config
        azure_openai_key = azure_openai_api_key or os.getenv('AZURE_OPENAI_API_KEY')
        azure_openai_endpoint = azure_openai_endpoint or os.getenv('AZURE_OPENAI_ENDPOINT')
        self.azure_openai_embedding_deployment = azure_openai_embedding_deployment or os.getenv('AZURE_OPENAI_EMBEDDING_DEPLOYMENT','text-embedding-3-large')

        if not self.search_service_name:
            raise ValueError("Azure Search service name is required.")
        if not self.search_api_key:
            raise ValueError("Azure Search API key is required.")
        if not azure_openai_key or not azure_openai_endpoint or not self.azure_openai_embedding_deployment:
            raise ValueError("Azure OpenAI API key, endpoint, and embedding deployment name are required.")

        # Azure Search client
        self.search_endpoint = f"https://{self.search_service_name}.search.windows.net"
        credential = AzureKeyCredential(self.search_api_key)
        
        self.search_client = SearchClient(
            endpoint=self.search_endpoint,
            index_name=self.index_name,
            credential=credential
        )

        # Azure OpenAI client
        self.azure_openai_client = AzureOpenAI(
            api_key=azure_openai_key,
            api_version="2024-02-01",
            azure_endpoint=azure_openai_endpoint
        )

        self.vector_dimensions = int(os.getenv('VECTOR_DIMENSIONS', '3072'))  # default for ada embeddings

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for the given text using Azure OpenAI"""
        try:
            response = self.azure_openai_client.embeddings.create(
                model=self.azure_openai_embedding_deployment,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise

    def vector_search(self, query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Perform vector search on the AI Search index
        
        Args:
            query_text (str): The text to search for
            top_k (int): Number of top results to return (default: 5)
            
        Returns:
            Dict containing search results
        """
        try:
            # Generate embedding for the query text
            query_vector = self.generate_embedding(query_text)
            
            # Create vectorized query
            vector_query = VectorizedQuery(
                vector=query_vector,
                k_nearest_neighbors=top_k,
                fields="content_vector"
                # fields="item_vector"
            )
            
            # Perform the search
            results = self.search_client.search(
                search_text=None,  # Pure vector search
                vector_queries=[vector_query],
                select=["id", "item_id", "item", "category", "approvals"],
                top=top_k
            )
            
            # Format results
            search_results = {
                "@odata.count": 0,
                "value": []
            }
            
            result_list = list(results)
            search_results["@odata.count"] = len(result_list)
            
            for result in result_list:
                formatted_result = {
                    "@search.score": result["@search.score"],
                    "id": result["id"],
                    "item_id": result["item_id"],
                    "item": result["item"],
                    "category": result["category"],
                    # "row_index": result["row_index"],
                    "approvals": result["approvals"]
                }
                search_results["value"].append(formatted_result)
            
            logger.info(f"Vector search completed. Found {len(result_list)} results for query.")
            return search_results
            
        except Exception as e:
            logger.error(f"Error performing vector search: {str(e)}")
            raise

    def hybrid_search(self, query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Perform hybrid search (text + vector) on the AI Search index
        
        Args:
            query_text (str): The text to search for
            top_k (int): Number of top results to return (default: 5)
            
        Returns:
            Dict containing search results
        """
        try:
            # Generate embedding for the query text
            query_vector = self.generate_embedding(query_text)
            
            # Create vectorized query
            vector_query = VectorizedQuery(
                vector=query_vector,
                k_nearest_neighbors=top_k,
                fields="item_vector"
            )
            
            # Perform hybrid search (text + vector)
            results = self.search_client.search(
                search_text=query_text,  # Text search
                vector_queries=[vector_query],  # Vector search
                select=["id", "item_id", "item", "row_index", "approvals"],
                top=top_k
            )
            
            # Format results
            search_results = {
                "@odata.count": 0,
                "value": []
            }
            
            result_list = list(results)
            search_results["@odata.count"] = len(result_list)
            
            for result in result_list:
                formatted_result = {
                    "@search.score": result["@search.score"],
                    "id": result["id"],
                    "item_id": result["item_id"],
                    "item": result["item"],
                    "row_index": result["row_index"],
                    "approvals": result["approvals"]
                }
                search_results["value"].append(formatted_result)
            
            logger.info(f"Hybrid search completed. Found {len(result_list)} results for query.")
            return search_results
            
        except Exception as e:
            logger.error(f"Error performing hybrid search: {str(e)}")
            raise

    def search_for_document_content(self, document_content: str, search_type: str = "vector", top_k: int = 5) -> Dict[str, Any]:
        """
        Search for relevant DoA items based on document content
        
        Args:
            document_content (str): Content extracted from document intelligence
            search_type (str): Type of search - "vector" or "hybrid" (default: "vector")
            top_k (int): Number of top results to return (default: 5)
            
        Returns:
            Dict containing search results
        """
        try:
            if search_type.lower() == "hybrid":
                return self.hybrid_search(document_content, top_k)
            else:
                return self.vector_search(document_content, top_k)
                
        except Exception as e:
            logger.error(f"Error searching for document content: {str(e)}")
            raise
