import json
import logging
import os
from typing import List, Dict, Any, Optional
from openai import AzureOpenAI

from openai_service import AzureOpenAIService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryClassifier:
    def __init__(self):
        self.azure_service = AzureOpenAIService()
        # self.azure_service = azure_service
    
    def classify_query(self, user_query: str) -> str:
        """
        Classify a user query into VALIDATE, NORMAL, or DOA categories
        
        Args:
            user_query: The user's input query
            
        Returns:
            JSON string with classification result
        """
        system_prompt = """You are a query classification system. Based on the user's query, classify it into one of these categories:

- VALIDATE: Queries asking to validate, verify, check, authenticate, or confirm documents
- DOA: Queries related to Delegation of Authority and approvals for different documents
- NORMAL: All other general queries, questions, requests for information, or standard interactions

Return ONLY a JSON object in this exact format: {"classification": "CATEGORY"}

Examples:
- "Can you validate this document?" → {"classification": "VALIDATE"}  
- "Can you do DOA(Delegation of Authority) check for this" → {"classification": "DOA"}
- "Hello" → {"classification": "NORMAL"}
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ]
        
        try:
            result = self.azure_service.chat_completion(
                messages=messages,
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=50     # Short response needed
            )
            
            if result["success"]:
                # Try to parse and validate the JSON response
                try:
                    response_json = json.loads(result["response"].strip())
                    classification = response_json.get("classification", "NORMAL")
                    
                    return classification
                    
                    # # Ensure it's one of the valid categories
                    # if classification in ["VALIDATE", "NORMAL", "DOA"]:
                    #     return json.dumps({"classification": classification})
                    # else:
                    #     return json.dumps({"classification": "NORMAL"})
                        
                except json.JSONDecodeError:
                    logger.error(f"Failed to parse JSON response: {result['response']}")
                    return json.dumps({"classification": "NORMAL"})
            else:
                logger.error(f"Chat completion failed: {result.get('error')}")
                return json.dumps({"classification": "NORMAL"})
                
        except Exception as e:
            logger.error(f"Error in query classification: {str(e)}")
            return json.dumps({"classification": "NORMAL"})
