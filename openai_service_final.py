import json
import logging
import os
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
from openai import AzureOpenAI

from vector_search_service import AISearchVectorQueryService
from cosmosdb_service import cosmos_db_client

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        
        # Initialize CosmosDB client and container
        container_name = "doa-conversation-db-container"
        self.db_client = cosmos_db_client
        self.container = self.db_client.get_container(container_name)
        
        # Maximum number of messages to keep in history (to manage token limits)
        self.max_history_length = 40
        self.pending_messages = []
        
        # Function definitions for OpenAI
        self.functions = [
            {
                "name": "extract_country_org_info",
                "description": "Extract country and organization information from user input when they provide this information for the first time",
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
                "description": "Search for DoA-related information when user asks specific questions about delegation of authority, approval processes, organizational policies, or business document analysis. Only use this when the query is related to DoA topics.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The user's DoA-related query to search for"
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of top search results to consider",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "clear_conversation_history",
                "description": "Clear the conversation history when user explicitly requests to start fresh or clear history",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        ]

    def get_conversation_history(self, session_id: str) -> List[Dict]:
        """Retrieve conversation history from CosmosDB for a specific session_id"""
        query = """
            SELECT c.role, c.content, c.function_call, c.name, c.timestamp 
            FROM c 
            WHERE c.session_id = @session_id 
            ORDER BY c.timestamp ASC
        """
        parameters = [{"name": "@session_id", "value": session_id}]
        
        try:
            items = list(
                self.container.query_items(
                    query=query, 
                    parameters=parameters, 
                    enable_cross_partition_query=True
                )
            )
            
            # Convert to the format expected by OpenAI
            conversation_history = []
            for item in items:
                message = {
                    "role": item.get("role"),
                    "content": item.get("content", "")
                }
                
                # Add optional fields if they exist
                if item.get("function_call"):
                    message["function_call"] = item.get("function_call")
                if item.get("name"):
                    message["name"] = item.get("name")
                    
                conversation_history.append(message)
            
            return conversation_history
            
        except Exception as e:
            logger.error(f"Error retrieving conversation history: {e}")
            return []

    # def add_to_history(self, session_id: str, role: str, content: str, 
    #                   function_call: Optional[Dict] = None, name: Optional[str] = None):
    #     """Add a message to the conversation history in CosmosDB"""
    #     try:
    #         message_item = {
    #             "id": str(uuid.uuid4()),
    #             "session_id": session_id,
    #             "role": role,
    #             "content": content,
    #             "timestamp": datetime.utcnow().isoformat()
    #         }
            
    #         # Add optional fields if they exist
    #         if function_call:
    #             message_item["function_call"] = function_call
    #         if name:
    #             message_item["name"] = name
            
    #         self.container.upsert_item(message_item)
    #         logger.info(f"Added message to history for session {session_id}")
            
    #     except Exception as e:
    #         logger.error(f"Error adding message to history: {e}")

    def add_to_pending_history(self, session_id: str, role: str, content: str, 
                              function_call: Optional[Dict] = None, name: Optional[str] = None):
        """Add a message to the pending batch instead of immediately writing to DB"""
        message_item = {
            "id": str(uuid.uuid4()),
            "session_id": session_id,
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        # Add optional fields if they exist
        if function_call:
            message_item["function_call"] = function_call
        if name:
            message_item["name"] = name
            
        self.pending_messages.append(message_item)
        logger.debug(f"Added message to pending batch for session {session_id}")
    
    def flush_pending_history(self, session_id: str):
        """Batch write all pending messages to Cosmos DB"""
        if not self.pending_messages:
            return
            
        try:
            # Filter messages for this session (in case of concurrent sessions)
            session_messages = [msg for msg in self.pending_messages if msg["session_id"] == session_id]
            
            if not session_messages:
                return
            
            # Batch upsert using Cosmos DB bulk operations
            for message in session_messages:
                self.container.upsert_item(message)
            
            # Alternative: If using Cosmos SDK that supports bulk operations
            # self.container.upsert_items(session_messages)
            
            logger.info(f"Batch updated {len(session_messages)} messages for session {session_id}")
            
            # Clear the pending messages for this session
            self.pending_messages = [msg for msg in self.pending_messages if msg["session_id"] != session_id]
            
        except Exception as e:
            logger.error(f"Error batch updating conversation history: {e}")
            # Clear pending messages even on error to prevent memory leaks
            self.pending_messages = [msg for msg in self.pending_messages if msg["session_id"] != session_id]
            raise

    def _manage_conversation_history(self, session_id: str):
        """Manage conversation history length by removing oldest messages if exceeding max_history_length"""
        try:
            # Get all messages for this session ordered by timestamp
            query = """
                SELECT c.id, c.timestamp 
                FROM c 
                WHERE c.session_id = @session_id 
                ORDER BY c.timestamp DESC
            """
            parameters = [{"name": "@session_id", "value": session_id}]
            
            items = list(
                self.container.query_items(
                    query=query, 
                    parameters=parameters, 
                    enable_cross_partition_query=True
                )
            )
            
            if len(items) > self.max_history_length:
                # Delete oldest messages (keep the newest ones)
                messages_to_delete = items[self.max_history_length:]
                
                for item in messages_to_delete:
                    self.container.delete_item(item=item["id"], partition_key=session_id)
                
                logger.info(f"Trimmed {len(messages_to_delete)} old messages for session {session_id}")
                
        except Exception as e:
            logger.error(f"Error managing conversation history: {e}")

    def get_user_context(self, session_id: str) -> Dict[str, Any]:
        """Get user context from conversation history"""
        # conversation_history = self.get_conversation_history(session_id)
        
        user_context = {
            "country": "qatar",
            "organization": "qataridiar",
            "search_index": "qatar-qataridiar-index"
        }
        
        # Look for function calls that set country/org info
        # for message in conversation_history:
        #     if message.get("role") == "function" and message.get("name") == "extract_country_org_info":
        #         try:
        #             function_result = json.loads(message.get("content", "{}"))
        #             if function_result.get("context"):
        #                 user_context.update(function_result["context"])
        #                 break
        #         except json.JSONDecodeError:
        #             continue
        
        return user_context

    def _create_system_prompt(self, user_context: Dict[str, Any]) -> str:
        """Create the system prompt based on current context"""
        
        base_prompt = """You are a Delegation of Authority (DoA) RAG chatbot. Your primary role is to help users with DoA-related queries by providing intelligent responses based on organizational policies and procedures.

**YOUR CAPABILITIES:**
- Answer questions about delegation of authority, approval processes, and organizational policies
- Search through DoA documentation when specific information is needed
- Provide general information about DoA concepts and principles
- Help users understand authority levels and approval workflows

**AUTHORITY LEVELS DEFINITIONS:**
- A: Authority to Approve - Final decision-making authority
- R: Authority to Review and Recommend - Must review and provide recommendations  
- P: Authority to Propose - Can initiate and propose the action
- I: Informed - Must be notified/kept informed
- N/O: Non-Objection from the Shareholder - Shareholder must not object (followed by priority number)

**INTELLIGENT SEARCH BEHAVIOR:**
- Use search function ONLY when users ask specific DoA-related questions that require detailed policy information
- For general conversations (greetings, capabilities, general DoA concepts), respond directly without searching
- For specific queries about approval processes, authority requirements, or organizational policies, use the search function"""

        if user_context["country"] and user_context["organization"]:
            base_prompt += f"""

**CURRENT USER CONTEXT:**
- Country: {user_context["country"]}
- Organization: {user_context["organization"]}
- Search Index: {user_context["search_index"]}

You can provide organization-specific DoA guidance when needed."""
        else:
            base_prompt += """

**USER CONTEXT:**
- If users mention their country and organization for the first time, extract and store this information
- This helps provide more targeted DoA guidance for their specific organizational context"""

        base_prompt += """

**GUIDELINES:**
- Always maintain a professional and helpful tone
- For casual greetings or general questions, respond directly without using search
- Use search only for specific DoA policy or process questions
- Provide clear explanations of DoA requirements when relevant
- Ask for clarification when needed"""

        return base_prompt

    def extract_country_org_info(self, country: str, organization: str) -> Dict[str, Any]:
        """Extract and store country and organization information"""
        try:
            # Clean and format the inputs
            country_clean = country.strip().lower()
            organization_clean = organization.strip().lower()
            
            # Create search index name
            search_index = f"{country_clean}-{organization_clean}-index"
            
            context = {
                "country": country_clean,
                "organization": organization_clean,
                "search_index": search_index
            }
            
            logger.info(f"User context updated - Country: {country_clean}, Org: {organization_clean}, Index: {search_index}")
            
            return {
                "success": True,
                "message": f"Thank you! I've recorded your country as '{country_clean}' and organization as '{organization_clean}'. I can now provide more targeted DoA guidance for your organization.",
                "context": context
            }
            
        except Exception as e:
            logger.error(f"Error extracting country/org info: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to process country and organization information."
            }

    def perform_doa_search_and_analysis(self, query: str, session_id: str, top_k: int = 5) -> Dict[str, Any]:
        """Perform DoA search and analysis using AI Search"""
        try:
            user_context = self.get_user_context(session_id)
            
            logger.info(f"Starting DoA search for query: {query}")
            
            # Perform vector search for relevant DoA items
            search_results = self.search_service.search_for_document_content(
                query, 
                search_type="vector", 
                top_k=top_k,
                # index_name=user_context.get("search_index")  # Use specific index if available
            )
            
            if search_results.get("@odata.count", 0) == 0:
                return {
                    "success": False,
                    "error": "No relevant DoA information found for your query",
                    "analysis": None
                }
            
            # Analyze with OpenAI
            analysis_result = self.analyze_doa_query_with_search(query, search_results)
            
            logger.info("DoA search and analysis completed successfully")
            return analysis_result
            
        except Exception as e:
            logger.error(f"Error in DoA search and analysis: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "analysis": None
            }

    def analyze_doa_query_with_search(self, query: str, search_results: dict) -> Dict[str, Any]:
        """Analyze DoA query with search results using GPT"""
        try:
            prompt = self._create_doa_search_analysis_prompt(query, search_results)
            
            messages = [
                {
                    "role": "system", 
                    "content": "You are an expert DoA analysis agent. Provide clear, actionable answers based on the search results and organizational policies."
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ]
            
            result = self.chat_completion(
                messages=messages,
                temperature=0.1,
                max_tokens=2000,
                top_p=0.9
            )
            
            if result["success"]:
                return {
                    "success": True,
                    "response": result["response"],
                    "search_results": search_results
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

    def _create_doa_search_analysis_prompt(self, query: str, search_results: dict) -> str:
        """Create a prompt for DoA analysis with search results"""
        formatted_results = self._format_search_results_for_prompt(search_results)
        
        prompt = f"""Based on the following user query and relevant DoA information from our organizational policies, provide a comprehensive answer.

**USER QUERY:**
{query}

**RELEVANT DoA INFORMATION FROM SEARCH:**
{formatted_results}

**INSTRUCTIONS:**
1. Answer the user's query directly and clearly
2. Reference the relevant DoA items that apply to their question
3. Explain any authority levels and approval processes that are relevant
4. Provide actionable guidance based on the organizational policies
5. Use natural language - no JSON or code formatting

Please provide your response:"""

        return prompt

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
{i}. DoA Item: {result.get("item", "N/A")}
   Authority Requirements:
{approvals_text}
   (Relevance Score: {result.get("@search.score", "N/A"):.4f})

"""
        else:
            formatted_results = "No relevant DoA items found in the search results."
        
        return formatted_results.strip()

    def clear_conversation_history_func(self, session_id: str) -> Dict[str, Any]:
        """Clear conversation history for a session"""
        try:
            query = "SELECT c.id FROM c WHERE c.session_id = @session_id"
            parameters = [{"name": "@session_id", "value": session_id}]
            
            items = list(
                self.container.query_items(
                    query=query, 
                    parameters=parameters, 
                    enable_cross_partition_query=True
                )
            )
            
            deleted_count = 0
            for item in items:
                self.container.delete_item(item=item["id"], partition_key=session_id)
                deleted_count += 1
            
            logger.info(f"Cleared {deleted_count} messages for session {session_id}")
            
            return {
                "success": True,
                "message": f"Conversation history cleared. Removed {deleted_count} messages."
            }
            
        except Exception as e:
            logger.error(f"Error clearing conversation history: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to clear conversation history."
            }

    def _call_function(self, function_name: str, arguments: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """Call the appropriate function based on OpenAI's function call"""
        if function_name == "extract_country_org_info":
            return self.extract_country_org_info(
                arguments.get("country", ""),
                arguments.get("organization", "")
            )
        elif function_name == "perform_doa_search_and_analysis":
            return self.perform_doa_search_and_analysis(
                arguments.get("query", ""),
                session_id,
                arguments.get("top_k", 5)
            )
        elif function_name == "clear_conversation_history":
            return self.clear_conversation_history_func(session_id)
        else:
            return {
                "success": False,
                "error": f"Unknown function: {function_name}"
            }

    def chat_completion(self, 
                       messages: List[Dict[str, str]], 
                       temperature: float = 0.7,
                       max_tokens: int = 1000,
                       top_p: float = 1.0,
                       frequency_penalty: float = 0.0,
                       presence_penalty: float = 0.0) -> Dict[str, Any]:
        """Generate chat completion using Azure OpenAI GPT model"""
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
            
            logging.info(f"OpenAI response received with finish reason: {response}")
            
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

    def process_user_query(self, user_query: str, session_id: str) -> Dict[str, Any]:
        """Process user query with intelligent function calling and batched history updates"""
        try:
            # Clear any pending messages from previous calls
            self.pending_messages = [msg for msg in self.pending_messages if msg["session_id"] != session_id]
            
            # Get conversation history from CosmosDB
            conversation_history = self.get_conversation_history(session_id)
            
            # Get user context
            user_context = self.get_user_context(session_id)
            
            # Initialize conversation history with system message if it's the first query
            if not conversation_history:
                system_content = self._create_system_prompt(user_context)
                self.add_to_pending_history(session_id, "system", system_content)
                conversation_history = [{"role": "system", "content": system_content}]
            
            # Add the current user query to pending history
            self.add_to_pending_history(session_id, "user", user_query)
            conversation_history.append({"role": "user", "content": user_query})
            
            # Call OpenAI with function calling enabled
            response = self.chat_completion(
                messages=conversation_history,
                temperature=0.1,
                max_tokens=2000
            )
            
            if not response["success"]:
                error_message = f"I apologize, but I encountered an error: {response['error']}"
                self.add_to_pending_history(session_id, "assistant", error_message)
                
                # Flush all pending messages at once
                self.flush_pending_history(session_id)
                
                return {
                    "success": False,
                    "response": error_message
                }
            
            # Check if OpenAI wants to call a function
            if response["function_call"]:
                function_name = response["function_call"].name
                function_args = json.loads(response["function_call"].arguments)
                
                logger.info(f"OpenAI calling function: {function_name}")
                
                # Add the assistant's function call to pending history
                self.add_to_pending_history(
                    session_id,
                    "assistant", 
                    "", 
                    function_call={
                        "name": function_name,
                        "arguments": json.dumps(function_args)
                    }
                )
                
                # Execute the function
                function_result = self._call_function(function_name, function_args, session_id)
                
                # Add function result to pending history
                self.add_to_pending_history(
                    session_id,
                    "function",
                    json.dumps(function_result),
                    name=function_name
                )
                
                # For the final response, we need to include pending messages in conversation history
                # Create a combined history including pending messages
                combined_history = conversation_history.copy()
                for pending_msg in self.pending_messages:
                    if pending_msg["session_id"] == session_id:
                        # Convert pending message format to OpenAI format
                        history_msg = {
                            "role": pending_msg["role"],
                            "content": pending_msg["content"]
                        }
                        if "function_call" in pending_msg:
                            history_msg["function_call"] = pending_msg["function_call"]
                        if "name" in pending_msg:
                            history_msg["name"] = pending_msg["name"]
                        combined_history.append(history_msg)
                
                # Get OpenAI to format the final response
                final_response = self.chat_completion(
                    messages=combined_history,
                    temperature=0.1,
                    max_tokens=1500
                )
                
                if final_response["success"]:
                    final_content = final_response["response"]
                    # Add the final assistant response to pending history
                    self.add_to_pending_history(session_id, "assistant", final_content)
                    
                    # Flush all pending messages at once
                    self.flush_pending_history(session_id)
                    
                    # Manage history length
                    self._manage_conversation_history(session_id)
                    
                    return {
                        "success": True,
                        "response": final_content
                    }
                else:
                    error_message = f"Error generating final response: {final_response['error']}"
                    self.add_to_pending_history(session_id, "assistant", error_message)
                    
                    # Flush all pending messages at once
                    self.flush_pending_history(session_id)
                    
                    return {
                        "success": False,
                        "response": error_message
                    }
            
            else:
                # Add the assistant's direct response to pending history
                assistant_response = response["response"]
                self.add_to_pending_history(session_id, "assistant", assistant_response)
                
                # Flush all pending messages at once
                self.flush_pending_history(session_id)
                
                # Manage history length
                self._manage_conversation_history(session_id)
                
                return {
                    "success": True,
                    "response": assistant_response
                }
                
        except Exception as e:
            error_message = f"I apologize, but I encountered an error processing your request: {str(e)}"
            logger.error(f"Error processing user query: {str(e)}")
            
            # Add error to pending history and flush
            self.add_to_pending_history(session_id, "assistant", error_message)
            self.flush_pending_history(session_id)
            
            return {
                "success": False,
                "response": error_message
            }
            
    # def process_user_query(self, user_query: str, session_id: str) -> Dict[str, Any]:
    #     """Process user query with intelligent function calling"""
    #     try:
    #         # Get conversation history from CosmosDB
    #         conversation_history = self.get_conversation_history(session_id)
            
    #         # Get user context
    #         user_context = self.get_user_context(session_id)
            
    #         # Initialize conversation history with system message if it's the first query
    #         if not conversation_history:
    #             system_content = self._create_system_prompt(user_context)
    #             self.add_to_history(session_id, "system", system_content)
    #             conversation_history = [{"role": "system", "content": system_content}]
            
    #         # Add the current user query to history
    #         self.add_to_history(session_id, "user", user_query)
    #         conversation_history.append({"role": "user", "content": user_query})
            
    #         # Call OpenAI with function calling enabled
    #         response = self.chat_completion(
    #             messages=conversation_history,
    #             temperature=0.1,
    #             max_tokens=1500
    #         )
            
    #         if not response["success"]:
    #             error_message = f"I apologize, but I encountered an error: {response['error']}"
    #             self.add_to_history(session_id, "assistant", error_message)
    #             return {
    #                 "success": False,
    #                 "response": error_message
    #             }
            
    #         # Check if OpenAI wants to call a function
    #         if response["function_call"]:
    #             function_name = response["function_call"].name
    #             function_args = json.loads(response["function_call"].arguments)
                
    #             logger.info(f"OpenAI calling function: {function_name}")
                
    #             # Add the assistant's function call to history
    #             self.add_to_history(
    #                 session_id,
    #                 "assistant", 
    #                 "", 
    #                 function_call={
    #                     "name": function_name,
    #                     "arguments": json.dumps(function_args)
    #                 }
    #             )
                
    #             # Execute the function
    #             function_result = self._call_function(function_name, function_args, session_id)
                
    #             # Add function result to history
    #             self.add_to_history(
    #                 session_id,
    #                 "function",
    #                 json.dumps(function_result),
    #                 name=function_name
    #             )
                
    #             # Get updated conversation history for final response
    #             updated_conversation_history = self.get_conversation_history(session_id)
                
    #             # Get OpenAI to format the final response
    #             final_response = self.chat_completion(
    #                 messages=updated_conversation_history,
    #                 temperature=0.1,
    #                 max_tokens=1500
    #             )
                
    #             if final_response["success"]:
    #                 final_content = final_response["response"]
    #                 # Add the final assistant response to history
    #                 self.add_to_history(session_id, "assistant", final_content)
                    
    #                 # Manage history length
    #                 self._manage_conversation_history(session_id)
                    
    #                 return {
    #                     "success": True,
    #                     "response": final_content
    #                 }
    #             else:
    #                 error_message = f"Error generating final response: {final_response['error']}"
    #                 self.add_to_history(session_id, "assistant", error_message)
    #                 return {
    #                     "success": False,
    #                     "response": error_message
    #                 }
            
    #         else:
    #             # Add the assistant's direct response to history
    #             assistant_response = response["response"]
    #             self.add_to_history(session_id, "assistant", assistant_response)
                
    #             # Manage history length
    #             self._manage_conversation_history(session_id)
                
    #             return {
    #                 "success": True,
    #                 "response": assistant_response
    #             }
                
    #     except Exception as e:
    #         error_message = f"I apologize, but I encountered an error processing your request: {str(e)}"
    #         logger.error(f"Error processing user query: {str(e)}")
            
    #         # Add error to history for context
    #         self.add_to_history(session_id, "assistant", error_message)
    #         return {
    #             "success": False,
    #             "response": error_message
    #         }