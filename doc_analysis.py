# from client_init import document_analysis_client, model_id
import json
import os
import logging
from azure.core.credentials import AzureKeyCredential
from azure.ai.formrecognizer import DocumentAnalysisClient

# Environment variables for Form Recognizer endpoint and key
endpoint = os.getenv("FORM_RECOGNIZER_ENDPOINT")
key = os.getenv("FORM_RECOGNIZER_KEY")
# model_id = os.getenv("CUSTOM_MODEL_ID")

# Initialize Document Analysis Client
document_analysis_client = DocumentAnalysisClient(
    endpoint=endpoint, credential=AzureKeyCredential(key)
)

def doc_analyzer(form_file):
    file_content = form_file.read()
    poller = document_analysis_client.begin_analyze_document(
            "prebuilt-document", document=file_content
        )
    result = poller.result()
    
    content = result.content
    logging.warning(f"Document analysis completed. Extracted content: {content}")
    
    return content