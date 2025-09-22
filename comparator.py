import json
import logging
import os
from typing import List, Dict, Any, Optional
from openai import AzureOpenAI

from openai_service import AzureOpenAIService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentComparator:
    def __init__(self, azure_service: AzureOpenAIService):
        self.azure_service = azure_service
    
    def compare_documents(self, document_content: str, template_content: str) -> str:
        """
        Compare document content with template and identify differences and missing information
        
        Args:
            document_content: The actual document content to be compared
            template_content: The template document content to compare against
            
        Returns:
            String with conversational analysis of document comparison
        """
        system_prompt = """You are a helpful document comparison assistant. Your task is to compare an actual document with a template document and provide a conversational analysis.

Analyze both documents carefully and provide a natural, conversational response that covers:

1. **Overall Assessment**: Start with a brief summary of how well the document matches the template
2. **Missing Information**: Clearly explain what important information or clauses are missing from the document compared to the template
3. **Different Clauses**: Highlight sections that exist in both documents but have different wording or content
4. **Additional Content**: Mention any extra information in the document that's not in the template
5. **Compliance Status**: Give a clear verdict on whether the document is compliant or not
6. **Recommendations**: Provide actionable suggestions for improving the document

Write in a friendly, professional tone as if you're explaining the comparison to a colleague. Use clear headings and bullet points where helpful. Be specific about the differences and provide examples where possible."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""Please compare the following documents:

TEMPLATE DOCUMENT:
{template_content}

ACTUAL DOCUMENT:
{document_content}

Provide a detailed comparison analysis."""}
        ]
        
        try:
            result = self.azure_service.chat_completion(
                messages=messages,
                temperature=0.3,  # Slightly higher for more natural conversation
                max_tokens=2500   # Allow for detailed conversational response
            )
            
            if result["success"]:
                return {
                    "success": True,
                    # "analysis": parsed_analysis,
                    "raw_response": result["response"].strip(),
                    "usage": result["usage"],
                    # "search_results": search_results
                }
            
            else:
                logger.error(f"Chat completion failed: {result.get('error')}")
                return f"I apologize, but I encountered an error while comparing the documents: {result.get('error')}. Please try again or contact support if the issue persists."
                
        except Exception as e:
            logger.error(f"Error in document comparison: {str(e)}")
            return f"I'm sorry, but there was an unexpected error during the document comparison: {str(e)}. Please ensure both documents are properly formatted and try again."
    
    def get_quick_summary(self, document_content: str, template_content: str) -> str:
        """
        Generate a quick conversational summary of document compliance
        
        Args:
            document_content: The actual document content
            template_content: The template document content
            
        Returns:
            String with brief conversational summary
        """
        system_prompt = """You are a helpful assistant that provides quick document compliance summaries. 

Compare the document with the template and provide a brief, conversational summary in 2-3 sentences covering:
- Overall compliance status (compliant/non-compliant/partially compliant)
- Most critical issues if any
- Quick recommendation

Keep it concise and friendly."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""Please provide a quick summary of how this document compares to the template:

TEMPLATE DOCUMENT:
{template_content}

ACTUAL DOCUMENT:
{document_content}"""}
        ]
        
        try:
            result = self.azure_service.chat_completion(
                messages=messages,
                temperature=0.2,
                max_tokens=200
            )
            
            if result["success"]:
                return result["response"].strip()
            else:
                return "I couldn't analyze the documents at this time. Please try again later."
                
        except Exception as e:
            logger.error(f"Error in quick summary: {str(e)}")
            return "Unable to generate summary due to a technical issue."


# Usage example and test function
def main():
    """Example usage of DocumentComparator"""
    try:
        # Create Azure OpenAI service instance
        azure_service = AzureOpenAIService()
        
        # Create document comparator
        comparator = DocumentComparator(azure_service)
        
        # Example template document
        template_doc = """
        EMPLOYMENT CONTRACT TEMPLATE
        
        1. PARTIES: This agreement is between [COMPANY_NAME] and [EMPLOYEE_NAME]
        2. POSITION: Employee shall serve as [JOB_TITLE]
        3. SALARY: Employee shall receive $[SALARY_AMOUNT] per year
        4. BENEFITS: Employee is entitled to health insurance, dental coverage, and 401k
        5. TERMINATION: Either party may terminate with 30 days written notice
        6. CONFIDENTIALITY: Employee agrees to maintain confidentiality of company information
        7. NON-COMPETE: Employee agrees not to compete for 12 months after termination
        """
        
        # Example actual document
        actual_doc = """
        EMPLOYMENT AGREEMENT
        
        1. PARTIES: This agreement is between ABC Corp and John Smith
        2. POSITION: Employee shall serve as Software Engineer
        3. SALARY: Employee shall receive $75,000 per year
        4. BENEFITS: Employee is entitled to health insurance and dental coverage
        5. TERMINATION: Either party may terminate with 14 days written notice
        6. CONFIDENTIALITY: Employee agrees to maintain confidentiality of company information
        8. STOCK OPTIONS: Employee shall receive 1000 stock options vesting over 4 years
        """
        
        # Compare documents
        result = comparator.compare_documents(actual_doc, template_doc)
        
        print("DOCUMENT COMPARISON ANALYSIS")
        print("="*50)
        print(result)
        print("\n" + "="*50 + "\n")
        
        # Get quick summary
        quick_summary = comparator.get_quick_summary(actual_doc, template_doc)
        print("QUICK SUMMARY:")
        print(quick_summary)
            
    except ValueError as e:
        print(f"Configuration error: {e}")
        print("Please ensure you have set the required environment variables for Azure OpenAI")

if __name__ == "__main__":
    main()