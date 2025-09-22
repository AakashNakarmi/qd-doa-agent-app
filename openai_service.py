import json
import logging
import os
from typing import List, Dict, Any, Optional
from openai import AzureOpenAI

from doc_analysis import doc_analyzer
from vector_search_service import AISearchVectorQueryService


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

conversation_history = []
document_context = ""

class AzureOpenAIService:
    def __init__(self):
        
        # Azure OpenAI config
        self.api_key = os.getenv('AZURE_OPENAI_API_KEY')
        self.endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
        self.gpt_deployment = os.getenv('AZURE_OPENAI_GPT_DEPLOYMENT', 'gpt-4o')
        self.api_version = os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-01')
        self.search_service = AISearchVectorQueryService()

        if not self.api_key or not self.endpoint or not self.gpt_deployment:
            raise ValueError("Azure OpenAI API key, endpoint, and GPT deployment name are required.")

        # Initialize Azure OpenAI client
        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint
        )
        
        # Maximum number of messages to keep in history (to manage token limits)
        self.max_history_length = 20
        
        # Store user context
        self.user_context = {
            "country": None,
            "organization": None,
            "search_index": None
        }
        
        # Function definitions for OpenAI
        self.functions = [
            {
                "name": "extract_country_org_info",
                "description": "Extract country and organization information from user input",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "country": {
                            "type": "string",
                            "description": "Country name extracted from user input"
                        },
                        "organization": {
                            "type": "string", 
                            "description": "Organization name extracted from user input"
                        }
                    },
                    "required": ["country", "organization"]
                }
            },
            {
                "name": "perform_doa_search_and_analysis",
                "description": "Activate this function when user have doa in his query, but after knowing the country and org name. Perform DoA search and analysis once country and org are known. Activate this function if both country and organization are available and when user provides document content to analyze.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        # "document_content": {
                        #     "type": "string",
                        #     "description": "Document content to analyze for DoA requirements"
                        # },
                        # "top_k": {
                        #     "type": "integer",
                        #     "description": "Number of top search results to consider",
                        #     "default": 5
                        # }
                    }
                    # "required": ["top_k"]
                }
            },
            {
                "name": "clear_conversation_history",
                "description": "Clear the conversation history and user context to start fresh",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        ]


############# Conversation History Management Functions #############
    def _manage_conversation_history(self):
        """Manage conversation history length to prevent token limit issues"""
        global conversation_history
        if len(conversation_history) > self.max_history_length:
            # Keep the system message and remove oldest user/assistant pairs
            system_messages = [msg for msg in conversation_history if msg["role"] == "system"]
            other_messages = [msg for msg in conversation_history if msg["role"] != "system"]
            
            # Keep the most recent messages
            recent_messages = other_messages[-(self.max_history_length - len(system_messages)):]
            
            conversation_history = system_messages + recent_messages
            logger.info(f"Conversation history trimmed to {len(conversation_history)} messages")

    def add_to_history(self, role: str, content: str, function_call: Optional[Dict] = None, name: Optional[str] = None):
        """Add a message to the conversation history"""
        global conversation_history
        message = {"role": role, "content": content}
        
        if function_call:
            message["function_call"] = function_call
        
        if name:
            message["name"] = name
            
        conversation_history.append(message)
        self._manage_conversation_history()

    def clear_conversation_history(self) -> Dict[str, Any]:
        """Clear the conversation history and user context"""
        global conversation_history
        history_length = len(conversation_history)
        conversation_history = []
        
        # Reset user context
        self.user_context = {
            "country": None,
            "organization": None,
            "search_index": None
        }
        
        return {
            "success": True,
            "message": f"Conversation history and user context cleared. Removed {history_length} messages.",
            "data": []
        }

    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get the current conversation history"""
        global conversation_history
        return conversation_history.copy()

############ Core Functionality #############

    def extract_country_org_info(self, country: str, organization: str) -> Dict[str, Any]:
        """Extract and store country and organization information"""
        try:
            # Clean and format the inputs
            country_clean = country.strip().lower()
            organization_clean = organization.strip().lower()
            
            # Create search index name
            search_index = f"{country_clean}-{organization_clean}-index"
            
            # Update user context
            self.user_context["country"] = country_clean
            self.user_context["organization"] = organization_clean
            self.user_context["search_index"] = search_index
            
            logger.info(f"User context updated - Country: {country_clean}, Org: {organization_clean}, Index: {search_index}")
            
            return {
                "success": True,
                "message": f"Thank you! I've recorded your country as '{country_clean}' and organization as '{organization_clean}'. The search index will be '{search_index}'. You can now provide document content for DoA analysis.",
                "context": self.user_context.copy()
            }
            
        except Exception as e:
            logger.error(f"Error extracting country/org info: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to process country and organization information."
            }

    def perform_doa_search_and_analysis(self, top_k: int = 5) -> Dict[str, Any]:
        """
        Perform DoA search and analysis using the established search index
        """
        global document_context
        
        di_result = doc_analyzer(document_context)
        
        try:
            # if not self.user_context["search_index"]:
            #     return {
            #         "success": False,
            #         "error": "Country and organization information not available. Please provide this information first.",
            #         "analysis": None
            #     }
            
            logger.info(f"Starting DoA analysis for index: {self.user_context['search_index']}")
            
            # Step 1: Vector search for relevant DoA items using specific index
            logger.info("Performing vector search for relevant DoA items...")
            
            document_content = di_result
            
            search_results = self.search_service.search_for_document_content(
                document_content, 
                search_type="vector", 
                top_k=5,
                # index_name=self.user_context["search_index"]  # Use specific index
            )
            
            if search_results.get("@odata.count", 0) == 0:
                return {
                    "success": False,
                    "error": f"No relevant DoA items found in index '{self.user_context['search_index']}'",
                    "analysis": None
                }
            
            # Step 2: Analyze with OpenAI
            logger.info("Analyzing document with OpenAI GPT model...")
            analysis_result = self.analyze_document_doa(document_content, search_results)
            
            logger.info("DoA analysis completed successfully")
            return analysis_result
            
        except Exception as e:
            logger.error(f"Error in DoA search and analysis: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "analysis": None
            }

    def analyze_document_doa(self, document_content: str, search_results: dict) -> Dict[str, Any]:
        """
        Analyze document content for Delegation of Authority requirements using GPT
        
        Args:
            document_content: Content extracted from the document
            search_results: Results from AI Search vector search
            
        Returns:
            Dict containing DoA analysis results
        """
        try:
            # Create the DoA analysis prompt
            prompt = self._create_doa_analysis_prompt(document_content, search_results)
            
            messages = [
                {
                    "role": "system", 
                    "content": "You are an expert Delegation of Authority (DoA) analysis agent with deep knowledge of corporate governance, approval processes, and organizational policies. You analyze business documents to determine appropriate DoA requirements with high accuracy and provide clear, actionable recommendations."
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ]
            
            # Call GPT with specific parameters for DoA analysis
            result = self.chat_completion(
                messages=messages,
                temperature=0.1,  # Low temperature for consistency
                max_tokens=2000,
                top_p=0.9
            )
            
            if result["success"]:
                return {
                    "success": True,
                    "message": result["response"],
                    "usage": result["usage"],
                    "search_results": search_results,
                    "search_index_used": self.user_context["search_index"]
                }
            else:
                return {
                    "success": False,
                    "error": result["error"],
                    "analysis": None
                }
                
        except Exception as e:
            logger.error(f"Error in DoA analysis: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "analysis": None
            }



############## OpenAI Interaction Functions ##############

    def _create_system_prompt(self) -> str:
        """Create the system prompt based on current context"""
        
        base_prompt = """You are a Delegation of Authority (DoA) Analysis Agent. Your primary role is to help users analyze business documents to determine appropriate DoA requirements based on organizational policies.

**WORKFLOW:**
1. First, you MUST obtain the user's country and organization name to determine the correct search index
2. Once you have both country and organization, you can proceed with DoA analysis
3. The search index format is: {country}-{organization}-index (e.g., qatar-lulugroup-index)

**AUTHORITY LEVELS DEFINITIONS:**
- A: Authority to Approve - Final decision-making authority
- R: Authority to Review and Recommend - Must review and provide recommendations  
- P: Authority to Propose - Can initiate and propose the action
- I: Informed - Must be notified/kept informed
- N/O: Non-Objection from the Shareholder - Shareholder must not object (followed by priority number)

**CURRENT USER CONTEXT:**"""

        if self.user_context["country"] and self.user_context["organization"]:
            base_prompt += f"""
- Country: {self.user_context["country"]}
- Organization: {self.user_context["organization"]}
- Search Index: {self.user_context["search_index"]}

You can now proceed with DoA analysis. When the user provides document content, use the perform_doa_search_and_analysis function."""
        else:
            missing_info = []
            if not self.user_context["country"]:
                missing_info.append("country")
            if not self.user_context["organization"]:
                missing_info.append("organization")
                
            base_prompt += f"""
- Missing Information: {', '.join(missing_info)}

You MUST ask the user to provide the missing information before proceeding with any DoA analysis. Be polite and explain why this information is needed."""

        base_prompt += """

**GUIDELINES:**
- Always maintain a professional and helpful tone
- Ask for clarification when needed
- Provide clear explanations of DoA requirements
- Focus on accuracy and compliance with organizational policies
- Keep conversation context for better assistance"""

        return base_prompt

    def _create_normal_query_prompt(self, query: str) -> str:
        """
        Create a conversational prompt for DoA analysis without JSON output.
        
        Args:
            document_content: Document content to analyze
            search_results: Relevant DoA items from search
            
        Returns:
            Formatted prompt string for chat-style analysis
        """
        
        # formatted_results = self._format_search_results_for_prompt(search_results)
        
        prompt = f"""You are a Delegation of Authority (DoA) Analysis Agent. 
    Your role is to analyze business documents and determine the appropriate DoA action item and required authority levels based on organizational policies.

    **AUTHORITY LEVELS DEFINITIONS:**
    - A: Authority to Approve - Final decision-making authority
    - R: Authority to Review and Recommend - Must review and provide recommendations
    - P: Authority to Propose - Can initiate and propose the action
    - I: Informed - Must be notified/kept informed
    - N/O: Non-Objection from the Shareholder - Shareholder must not object (followed by priority number)

    This is the user query:
    {query}
    
    Guardrails:
    - Do not output JSON or code blocks
    - Provide a concise, natural language response
    - You are a Delegation of Authority (DoA) Analysis Agent and so do not provide any other type of analysis or information
    - Do not include any irrelevant information or context. Do not answer to query if you the query is not related to DoA analysis.
    
    """

        return prompt

    def _create_doa_analysis_prompt(self, document_content: str, search_results: dict) -> str:
        """
        Create a conversational prompt for DoA analysis without JSON output.
        
        Args:
            document_content: Document content to analyze
            search_results: Relevant DoA items from search
            
        Returns:
            Formatted prompt string for chat-style analysis
        """
        
        formatted_results = self._format_search_results_for_prompt(search_results)
        
        prompt = f"""You are a Delegation of Authority (DoA) Analysis Agent. 
Your role is to analyze business documents and determine the appropriate DoA action item and required authority levels based on organizational policies.

**AUTHORITY LEVELS DEFINITIONS:**
- A: Authority to Approve - Final decision-making authority
- R: Authority to Review and Recommend - Must review and provide recommendations
- P: Authority to Propose - Can initiate and propose the action
- I: Informed - Must be notified/kept informed
- N/O: Non-Objection from the Shareholder - Shareholder must not object (followed by priority number)

**DOCUMENT CONTENT TO ANALYZE:**
{document_content}

**RELEVANT DoA ITEMS FROM ORGANIZATIONAL POLICIES:**
{formatted_results}

**ANALYSIS INSTRUCTIONS:**
1. Carefully analyze the document to understand the business action or decision being proposed.
2. Compare the document with the relevant DoA items from the search results above.
3. Identify the most appropriate DoA item that matches the document's purpose and scope.
4. State the levels of approval required (A, R, P, I, N/O) and which positions hold these authorities.
5. Mention only the key action item and its approval workflow — no JSON, no coding format.
6. Provide a concise reasoning for your choice.

**RESPONSE FORMAT:**
Respond in natural language. Clearly state:
- The matching action item from the DoA matrix
- The levels of approvals required and by whom
- A brief reasoning for why this action item applies

Please analyze the document and provide your comprehensive assessment in a conversational style:
"""

        return prompt

    def _call_function(self, function_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Call the appropriate function based on OpenAI's function call"""
        if function_name == "extract_country_org_info":
            return self.extract_country_org_info(
                arguments.get("country", ""),
                arguments.get("organization", "")
            )
        elif function_name == "perform_doa_search_and_analysis":
            return self.perform_doa_search_and_analysis(
                # arguments.get("document_content", ""),
                # arguments.get("top_k", 5)
            )
        elif function_name == "clear_conversation_history":
            return self.clear_conversation_history()
        else:
            return {
                "success": False,
                "error": f"Unknown function: {function_name}",
                "data": []
            }

    def chat_completion(self, 
                       messages: List[Dict[str, str]], 
                       temperature: float = 0.7,
                       max_tokens: int = 1000,
                       top_p: float = 1.0,
                       frequency_penalty: float = 0.0,
                       presence_penalty: float = 0.0) -> Dict[str, Any]:
        """
        Generate chat completion using Azure OpenAI GPT model
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Controls randomness (0.0 to 2.0)
            max_tokens: Maximum tokens in response
            top_p: Controls diversity via nucleus sampling
            frequency_penalty: Decreases likelihood of repeating tokens
            presence_penalty: Increases likelihood of talking about new topics
            
        Returns:
            Dict containing the response and metadata
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.gpt_deployment,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                functions=self.functions,
                function_call="auto"
            )
            
            return {
                "success": True,
                "response": response.choices[0].message.content,
                "function_call": response.choices[0].message.function_call,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                "model": response.model,
                "finish_reason": response.choices[0].finish_reason
            }
            
        except Exception as e:
            logger.error(f"Error in chat completion: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "response": None,
                "function_call": None
            }

    def get_user_context(self) -> Dict[str, Any]:
        """Get the current user context"""
        return self.user_context.copy()

    def analyze_normal_query(self, user_query: str) -> Dict[str, Any]:
        """
        Analyze document content for Delegation of Authority requirements using GPT
        
        Args:
            document_content: Content extracted from the document
            search_results: Results from AI Search vector search
            
        Returns:
            Dict containing DoA analysis results
        """
        try:
            # Create the DoA analysis prompt
            prompt = self._create_normal_query_prompt(query = user_query)
            
            messages = [
                {
                    "role": "system", 
                    "content": "You are an expert Delegation of Authority (DoA) analysis agent with deep knowledge of corporate governance, approval processes, and organizational policies. You analyze business documents to determine appropriate DoA requirements with high accuracy and provide clear, actionable recommendations."
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ]
            
            # Call GPT with specific parameters for DoA analysis
            result = self.chat_completion(
                messages=messages,
                temperature=0.1,  # Low temperature for consistency
                max_tokens=2000,
                top_p=0.9
            )
            
            if result["success"]:
                # Try to parse the JSON response
                # parsed_analysis = self._parse_doa_response(result["response"])
                
                return {
                    "success": True,
                    # "analysis": parsed_analysis,
                    "message": result["response"],
                    "usage": result["usage"],
                    # "search_results": search_results
                }
            else:
                return {
                    "success": False,
                    "error": result["error"],
                    "analysis": None
                }
                
        except Exception as e:
            logger.error(f"Error in DoA analysis: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "analysis": None
            }
           
    def _format_search_results_for_prompt(self, search_results: dict) -> str:
        """Format search results for inclusion in the prompt"""
        formatted_results = ""
        
        if "value" in search_results and search_results["value"]:
            for i, result in enumerate(search_results["value"], 1):
                try:
                    approvals_dict = json.loads(result.get("approvals", "{}"))
                    formatted_approvals = []
                    
                    for position, authority in approvals_dict.items():
                        if authority and authority != ":UNSELECTED:":
                            formatted_approvals.append(f"    {position}: {authority}")
                    
                    approvals_text = "\n".join(formatted_approvals) if formatted_approvals else "    No valid approvals defined"
                    
                except json.JSONDecodeError:
                    approvals_text = f"    {result.get('approvals', 'Invalid approval format')}"
                
                formatted_results += f"""
                {i}. DoA Item ID: {result.get("item_id", "N/A")}
                Description: {result.get("item", "N/A")}
                Search Relevance Score: {result.get("@search.score", "N/A"):.4f}
                Authority Requirements:
                {approvals_text}
                
                """
        else:
            formatted_results = "No relevant DoA items found in the search results."
        
        return formatted_results.strip()

    def process_user_query(self, document_content:str, user_query: str) -> str:
        """
        Process user query with the new workflow:
        1. Check if country and org are known
        2. If not, extract them from user input
        3. If known, proceed with DoA analysis
        """
        global conversation_history
        global document_context
        
        document_context = document_content
        
        try:
            # Initialize conversation history with system message if it's the first query
            if not conversation_history:
                system_content = self._create_system_prompt()
                self.add_to_history("system", system_content)
            
            # Add the current user query to history
            self.add_to_history("user", user_query)
            
            # Prepare messages for OpenAI API call
            messages = conversation_history.copy()
            
            # Call OpenAI with function calling enabled
            response = self.chat_completion(
                messages=messages,
                temperature=0.1,
                max_tokens=1500
            )
            
            if not response["success"]:
                error_message = f"I apologize, but I encountered an error: {response['error']}"
                self.add_to_history("assistant", error_message)
                return error_message
            
            # Check if OpenAI wants to call a function
            if response["function_call"]:
                function_name = response["function_call"].name
                function_args = json.loads(response["function_call"].arguments)
                
                logger.info(f"OpenAI calling function: {function_name}")
                
                # Add the assistant's function call to history
                self.add_to_history(
                    "assistant", 
                    "", 
                    function_call={
                        "name": function_name,
                        "arguments": json.dumps(function_args)
                    }
                )
                
                # Execute the function
                function_result = self._call_function(function_name, function_args)
                
                # Add function result to history
                self.add_to_history(
                    "function",
                    json.dumps(function_result),
                    name=function_name
                )
                
                # Get OpenAI to format the final response with updated conversation history
                final_response = self.chat_completion(
                    messages=conversation_history,
                    temperature=0.1,
                    max_tokens=1500
                )
                
                if final_response["success"]:
                    final_content = final_response["response"]
                    # Add the final assistant response to history
                    self.add_to_history("assistant", final_content)
                    # return final_content
                    return {
                        "success": True,
                        "message": final_content
                    }
                else:
                    error_message = f"Error generating final response: {final_response['error']}"
                    self.add_to_history("assistant", error_message)
                    return error_message
            
            else:
                # Add the assistant's direct response to history
                assistant_response = response["response"]
                self.add_to_history("assistant", assistant_response)
                # return assistant_response
                return {
                    "success": True,
                    "response": assistant_response
                }
                
        except Exception as e:
            error_message = f"I apologize, but I encountered an error processing your request: {str(e)}"
            logger.error(f"Error processing user query: {str(e)}")
            
            # Add error to history for context
            self.add_to_history("assistant", error_message)
            return error_message
