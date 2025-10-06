#!/usr/bin/env python3
"""
Simple JAMA MCP Server with Enhanced NLP Search
A focused MCP server for JAMA requirement searching using natural language processing.

Features:
- Semantic search across JAMA requirements
- Business rule extraction and search
- Entity extraction and keyword analysis
- Vector-based similarity matching
- Real-time requirement processing
"""

import asyncio
import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import spacy
from sklearn.metrics.pairwise import cosine_similarity
import requests
from requests.auth import HTTPBasicAuth

from mcp.server import Server
from mcp.types import Tool, TextContent, CallToolResult, ListToolsResult
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class JamaRequirement:
    """Simple JAMA requirement representation."""
    id: str
    title: str
    description: str
    item_type: str
    project_id: str
    created_date: str
    tags: List[str] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []


@dataclass
class SearchResult:
    """Search result with relevance scoring."""
    requirement: JamaRequirement
    relevance_score: float
    match_type: str  # 'semantic', 'keyword', 'business_rule'
    matched_content: str = ""
    business_rules: List[str] = None
    
    def __post_init__(self):
        if self.business_rules is None:
            self.business_rules = []


class SimpleJamaClient:
    """Simplified JAMA Connect API client."""
    
    def __init__(self, base_url: str, username: str, password: str):
        self.base_url = base_url.rstrip('/')
        self.auth = HTTPBasicAuth(username, password)
        self.session = requests.Session()
        self.session.auth = self.auth
        
    def test_connection(self) -> Dict[str, Any]:
        """Test connection to JAMA."""
        try:
            response = self.session.get(f"{self.base_url}/rest/v1/abstractitems", 
                                      params={"maxResults": 1})
            if response.status_code == 200:
                return {"success": True, "message": "Connection successful"}
            else:
                return {"success": False, "message": f"HTTP {response.status_code}"}
        except Exception as e:
            return {"success": False, "message": str(e)}
    
    def get_requirements(self, project_id: int, max_results: int = 100) -> List[JamaRequirement]:
        """Fetch requirements from JAMA project."""
        try:
            params = {
                "project": project_id,
                "maxResults": max_results
            }
            
            response = self.session.get(f"{self.base_url}/rest/v1/abstractitems", 
                                      params=params)
            
            if response.status_code != 200:
                logger.error(f"Failed to fetch requirements: {response.status_code}")
                return []
            
            data = response.json()
            requirements = []
            
            for item in data.get("data", []):
                fields = item.get("fields", {})
                req = JamaRequirement(
                    id=str(item.get("id")),
                    title=fields.get("name", ""),
                    description=fields.get("description", ""),
                    item_type=item.get("itemType", {}).get("display", ""),
                    project_id=str(project_id),
                    created_date=item.get("createdDate", ""),
                    tags=fields.get("tags", [])
                )
                requirements.append(req)
            
            return requirements
            
        except Exception as e:
            logger.error(f"Error fetching requirements: {e}")
            return []


class NLPProcessor:
    """Enhanced NLP processor for requirement analysis."""
    
    def __init__(self):
        self.nlp = None
        self.sentence_model = None
        self.business_rule_patterns = [
            r"if\s+(.+?)\s+then\s+(.+)",
            r"when\s+(.+?)\s+must\s+(.+)",
            r"shall\s+(.+?)\s+if\s+(.+)",
            r"must\s+(.+?)\s+when\s+(.+)",
            r"should\s+(.+?)\s+unless\s+(.+)"
        ]
        
    async def initialize(self):
        """Initialize NLP models."""
        try:
            # Load spaCy model
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("✓ spaCy model loaded")
            
            # Load sentence transformer
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("✓ Sentence transformer loaded")
            
        except Exception as e:
            logger.error(f"Failed to initialize NLP models: {e}")
            # Fallback: create minimal NLP processor
            self.nlp = None
            self.sentence_model = None
    
    def extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text."""
        if not self.nlp:
            # Simple keyword extraction fallback
            words = text.lower().split()
            keywords = [w for w in words if len(w) > 3 and w.isalpha()]
            return list(set(keywords[:10]))
        
        doc = self.nlp(text)
        keywords = []
        
        # Extract entities
        for ent in doc.ents:
            if ent.label_ in ["ORG", "PERSON", "PRODUCT", "MONEY", "PERCENT"]:
                keywords.append(ent.text.lower())
        
        # Extract important nouns and adjectives
        for token in doc:
            if (token.pos_ in ["NOUN", "ADJ"] and 
                not token.is_stop and 
                len(token.text) > 3 and
                token.text.isalpha()):
                keywords.append(token.lemma_.lower())
        
        return list(set(keywords[:15]))
    
    def extract_business_rules(self, text: str) -> List[str]:
        """Extract business rules from requirement text."""
        import re
        rules = []
        
        for pattern in self.business_rule_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                rule = match.group(0)
                if len(rule) > 20:  # Filter out very short matches
                    rules.append(rule.strip())
        
        # Look for modal verbs indicating rules
        if self.nlp:
            doc = self.nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents]
            
            for sentence in sentences:
                sentence_lower = sentence.lower()
                if any(modal in sentence_lower for modal in 
                      ["must", "shall", "should", "required", "mandatory"]):
                    if len(sentence) > 30:  # Avoid trivial sentences
                        rules.append(sentence)
        
        return list(set(rules[:5]))  # Return top 5 unique rules
    
    def generate_embedding(self, text: str) -> Optional[np.ndarray]:
        """Generate embedding for text."""
        if not self.sentence_model:
            return None
        
        try:
            embedding = self.sentence_model.encode([text])[0]
            return embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between embeddings."""
        if embedding1 is None or embedding2 is None:
            return 0.0
        
        try:
            similarity = cosine_similarity([embedding1], [embedding2])[0][0]
            return float(similarity)
        except Exception:
            return 0.0


class RequirementDatabase:
    """In-memory database for processed requirements."""
    
    def __init__(self):
        self.requirements: Dict[str, JamaRequirement] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self.keywords: Dict[str, List[str]] = {}
        self.business_rules: Dict[str, List[str]] = {}
        
    def add_requirement(self, req: JamaRequirement, embedding: np.ndarray = None, 
                       keywords: List[str] = None, business_rules: List[str] = None):
        """Add requirement to database."""
        self.requirements[req.id] = req
        if embedding is not None:
            self.embeddings[req.id] = embedding
        if keywords:
            self.keywords[req.id] = keywords
        if business_rules:
            self.business_rules[req.id] = business_rules
    
    def search_by_keywords(self, query_keywords: List[str], limit: int = 10) -> List[SearchResult]:
        """Search requirements by keyword matching."""
        results = []
        
        for req_id, req_keywords in self.keywords.items():
            if req_id not in self.requirements:
                continue
                
            # Calculate keyword overlap
            overlap = len(set(query_keywords) & set(req_keywords))
            if overlap > 0:
                score = overlap / max(len(query_keywords), len(req_keywords))
                result = SearchResult(
                    requirement=self.requirements[req_id],
                    relevance_score=score,
                    match_type="keyword",
                    matched_content=", ".join(set(query_keywords) & set(req_keywords))
                )
                results.append(result)
        
        # Sort by relevance score
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results[:limit]
    
    def search_by_embedding(self, query_embedding: np.ndarray, nlp_processor: NLPProcessor, 
                           threshold: float = 0.7, limit: int = 10) -> List[SearchResult]:
        """Search requirements by semantic similarity."""
        results = []
        
        for req_id, req_embedding in self.embeddings.items():
            if req_id not in self.requirements:
                continue
                
            similarity = nlp_processor.calculate_similarity(query_embedding, req_embedding)
            if similarity >= threshold:
                result = SearchResult(
                    requirement=self.requirements[req_id],
                    relevance_score=similarity,
                    match_type="semantic",
                    matched_content="semantic similarity"
                )
                results.append(result)
        
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results[:limit]
    
    def search_business_rules(self, query: str, limit: int = 10) -> List[SearchResult]:
        """Search business rules within requirements."""
        results = []
        query_lower = query.lower()
        
        for req_id, rules in self.business_rules.items():
            if req_id not in self.requirements:
                continue
                
            matched_rules = []
            for rule in rules:
                if query_lower in rule.lower():
                    matched_rules.append(rule)
            
            if matched_rules:
                score = len(matched_rules) / len(rules) if rules else 0
                result = SearchResult(
                    requirement=self.requirements[req_id],
                    relevance_score=score,
                    match_type="business_rule",
                    matched_content="; ".join(matched_rules[:2]),  # Show first 2 matches
                    business_rules=matched_rules
                )
                results.append(result)
        
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results[:limit]


class SimpleJamaMCPServer:
    """Simple JAMA MCP Server with NLP search capabilities."""
    
    def __init__(self, jama_url: str, username: str, password: str):
        self.server = Server("simple-jama-mcp-server")
        self.jama_client = SimpleJamaClient(jama_url, username, password)
        self.nlp_processor = NLPProcessor()
        self.db = RequirementDatabase()
        self.is_initialized = False
        
        self._setup_handlers()
    
    async def initialize(self):
        """Initialize the server."""
        if self.is_initialized:
            return
            
        logger.info("Initializing Simple JAMA MCP Server...")
        
        # Test JAMA connection
        connection_result = self.jama_client.test_connection()
        if not connection_result["success"]:
            logger.warning(f"JAMA connection issue: {connection_result['message']}")
        else:
            logger.info("✓ JAMA connection successful")
        
        # Initialize NLP processor
        await self.nlp_processor.initialize()
        
        self.is_initialized = True
        logger.info("🚀 Simple JAMA MCP Server initialized")
    
    def _setup_handlers(self):
        """Setup MCP tool handlers."""
        
        @self.server.list_tools()
        async def handle_list_tools() -> ListToolsResult:
            return ListToolsResult(
                tools=[
                    Tool(
                        name="search_requirements",
                        description="Search JAMA requirements using natural language with semantic matching",
                        inputSchema={
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Natural language search query"
                                },
                                "project_id": {
                                    "type": "integer",
                                    "description": "JAMA project ID to search"
                                },
                                "search_type": {
                                    "type": "string",
                                    "enum": ["semantic", "keyword", "business_rules", "all"],
                                    "description": "Type of search to perform",
                                    "default": "all"
                                },
                                "similarity_threshold": {
                                    "type": "number",
                                    "description": "Minimum similarity threshold for semantic search",
                                    "default": 0.7,
                                    "minimum": 0.0,
                                    "maximum": 1.0
                                },
                                "max_results": {
                                    "type": "integer",
                                    "description": "Maximum number of results",
                                    "default": 10,
                                    "minimum": 1,
                                    "maximum": 50
                                }
                            },
                            "required": ["query", "project_id"]
                        }
                    ),
                    Tool(
                        name="ingest_project",
                        description="Load and process requirements from a JAMA project",
                        inputSchema={
                            "type": "object",
                            "properties": {
                                "project_id": {
                                    "type": "integer",
                                    "description": "JAMA project ID to ingest"
                                },
                                "max_requirements": {
                                    "type": "integer",
                                    "description": "Maximum number of requirements to process",
                                    "default": 100,
                                    "minimum": 1,
                                    "maximum": 1000
                                }
                            },
                            "required": ["project_id"]
                        }
                    ),
                    Tool(
                        name="analyze_requirement",
                        description="Perform detailed NLP analysis on a specific requirement",
                        inputSchema={
                            "type": "object",
                            "properties": {
                                "requirement_id": {
                                    "type": "string",
                                    "description": "JAMA requirement ID to analyze"
                                }
                            },
                            "required": ["requirement_id"]
                        }
                    ),
                    Tool(
                        name="find_similar_requirements",
                        description="Find requirements similar to a given text or requirement",
                        inputSchema={
                            "type": "object",
                            "properties": {
                                "reference_text": {
                                    "type": "string",
                                    "description": "Reference text to find similar requirements"
                                },
                                "similarity_threshold": {
                                    "type": "number",
                                    "description": "Minimum similarity threshold",
                                    "default": 0.7,
                                    "minimum": 0.0,
                                    "maximum": 1.0
                                },
                                "max_results": {
                                    "type": "integer",
                                    "description": "Maximum number of results",
                                    "default": 10,
                                    "minimum": 1,
                                    "maximum": 50
                                }
                            },
                            "required": ["reference_text"]
                        }
                    ),
                    Tool(
                        name="get_server_status",
                        description="Get current server status and statistics",
                        inputSchema={
                            "type": "object",
                            "properties": {}
                        }
                    )
                ]
            )
        
        @self.server.call_tool()
        async def handle_call_tool(name: str, arguments: dict) -> CallToolResult:
            try:
                if not self.is_initialized:
                    await self.initialize()
                
                if name == "search_requirements":
                    result = await self._search_requirements(arguments)
                elif name == "ingest_project":
                    result = await self._ingest_project(arguments)
                elif name == "analyze_requirement":
                    result = await self._analyze_requirement(arguments)
                elif name == "find_similar_requirements":
                    result = await self._find_similar_requirements(arguments)
                elif name == "get_server_status":
                    result = await self._get_server_status(arguments)
                else:
                    raise ValueError(f"Unknown tool: {name}")
                
                return CallToolResult(
                    content=[TextContent(type="text", text=json.dumps(result, indent=2, default=str))]
                )
                
            except Exception as e:
                logger.error(f"Error executing tool {name}: {e}")
                error_result = {
                    "error": str(e),
                    "tool": name,
                    "timestamp": datetime.now().isoformat()
                }
                return CallToolResult(
                    content=[TextContent(type="text", text=json.dumps(error_result, indent=2))]
                )
    
    async def _search_requirements(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle requirement search."""
        query = args["query"]
        project_id = args["project_id"]
        search_type = args.get("search_type", "all")
        similarity_threshold = args.get("similarity_threshold", 0.7)
        max_results = args.get("max_results", 10)
        
        logger.info(f"Searching requirements: '{query}' in project {project_id}")
        
        # Check if project data is loaded
        project_reqs = [req for req in self.db.requirements.values() 
                       if req.project_id == str(project_id)]
        
        if not project_reqs:
            return {
                "error": f"No requirements loaded for project {project_id}",
                "suggestion": "Please run ingest_project first"
            }
        
        all_results = []
        
        # Keyword search
        if search_type in ["keyword", "all"]:
            query_keywords = self.nlp_processor.extract_keywords(query)
            keyword_results = self.db.search_by_keywords(query_keywords, max_results)
            all_results.extend(keyword_results)
        
        # Semantic search
        if search_type in ["semantic", "all"] and self.nlp_processor.sentence_model:
            query_embedding = self.nlp_processor.generate_embedding(query)
            if query_embedding is not None:
                semantic_results = self.db.search_by_embedding(
                    query_embedding, self.nlp_processor, similarity_threshold, max_results
                )
                all_results.extend(semantic_results)
        
        # Business rule search
        if search_type in ["business_rules", "all"]:
            rule_results = self.db.search_business_rules(query, max_results)
            all_results.extend(rule_results)
        
        # Remove duplicates and sort by relevance
        unique_results = {}
        for result in all_results:
            req_id = result.requirement.id
            if req_id not in unique_results or result.relevance_score > unique_results[req_id].relevance_score:
                unique_results[req_id] = result
        
        final_results = list(unique_results.values())
        final_results.sort(key=lambda x: x.relevance_score, reverse=True)
        final_results = final_results[:max_results]
        
        # Format results
        formatted_results = []
        for result in final_results:
            formatted_result = {
                "requirement_id": result.requirement.id,
                "title": result.requirement.title,
                "description": result.requirement.description[:300] + "..." if len(result.requirement.description) > 300 else result.requirement.description,
                "relevance_score": round(result.relevance_score, 3),
                "match_type": result.match_type,
                "matched_content": result.matched_content,
                "item_type": result.requirement.item_type,
                "tags": result.requirement.tags
            }
            if result.business_rules:
                formatted_result["business_rules"] = result.business_rules[:3]  # Show top 3
            formatted_results.append(formatted_result)
        
        return {
            "query": query,
            "project_id": project_id,
            "search_type": search_type,
            "results": formatted_results,
            "total_found": len(formatted_results),
            "search_parameters": {
                "similarity_threshold": similarity_threshold,
                "max_results": max_results
            },
            "timestamp": datetime.now().isoformat()
        }
    
    async def _ingest_project(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle project ingestion."""
        project_id = args["project_id"]
        max_requirements = args.get("max_requirements", 100)
        
        logger.info(f"Ingesting project {project_id} (max {max_requirements} requirements)")
        
        # Fetch requirements from JAMA
        requirements = self.jama_client.get_requirements(project_id, max_requirements)
        
        if not requirements:
            return {
                "error": f"No requirements found in project {project_id}",
                "project_id": project_id
            }
        
        # Process requirements with NLP
        processed_count = 0
        for req in requirements:
            # Extract keywords
            keywords = self.nlp_processor.extract_keywords(req.description)
            
            # Extract business rules
            business_rules = self.nlp_processor.extract_business_rules(req.description)
            
            # Generate embedding
            embedding = self.nlp_processor.generate_embedding(req.description)
            
            # Add to database
            self.db.add_requirement(req, embedding, keywords, business_rules)
            processed_count += 1
        
        logger.info(f"Processed {processed_count} requirements")
        
        return {
            "project_id": project_id,
            "requirements_loaded": len(requirements),
            "requirements_processed": processed_count,
            "nlp_features": {
                "keywords_extracted": True,
                "business_rules_extracted": True,
                "embeddings_generated": self.nlp_processor.sentence_model is not None
            },
            "timestamp": datetime.now().isoformat()
        }
    
    async def _analyze_requirement(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle requirement analysis."""
        requirement_id = args["requirement_id"]
        
        if requirement_id not in self.db.requirements:
            return {
                "error": f"Requirement {requirement_id} not found",
                "suggestion": "Please ensure the requirement is loaded via ingest_project"
            }
        
        req = self.db.requirements[requirement_id]
        keywords = self.db.keywords.get(requirement_id, [])
        business_rules = self.db.business_rules.get(requirement_id, [])
        
        analysis = {
            "requirement_id": requirement_id,
            "title": req.title,
            "description": req.description,
            "item_type": req.item_type,
            "project_id": req.project_id,
            "created_date": req.created_date,
            "tags": req.tags,
            "nlp_analysis": {
                "keywords": keywords,
                "keyword_count": len(keywords),
                "business_rules": business_rules,
                "business_rule_count": len(business_rules),
                "has_embedding": requirement_id in self.db.embeddings,
                "text_length": len(req.description),
                "word_count": len(req.description.split())
            }
        }
        
        return analysis
    
    async def _find_similar_requirements(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle finding similar requirements."""
        reference_text = args["reference_text"]
        similarity_threshold = args.get("similarity_threshold", 0.7)
        max_results = args.get("max_results", 10)
        
        if not self.nlp_processor.sentence_model:
            return {
                "error": "Semantic similarity search not available",
                "suggestion": "Sentence transformer model not loaded"
            }
        
        # Generate embedding for reference text
        reference_embedding = self.nlp_processor.generate_embedding(reference_text)
        if reference_embedding is None:
            return {
                "error": "Failed to generate embedding for reference text"
            }
        
        # Find similar requirements
        results = self.db.search_by_embedding(
            reference_embedding, self.nlp_processor, similarity_threshold, max_results
        )
        
        formatted_results = []
        for result in results:
            formatted_result = {
                "requirement_id": result.requirement.id,
                "title": result.requirement.title,
                "description": result.requirement.description[:200] + "..." if len(result.requirement.description) > 200 else result.requirement.description,
                "similarity_score": round(result.relevance_score, 3),
                "project_id": result.requirement.project_id,
                "item_type": result.requirement.item_type
            }
            formatted_results.append(formatted_result)
        
        return {
            "reference_text": reference_text[:100] + "..." if len(reference_text) > 100 else reference_text,
            "results": formatted_results,
            "total_found": len(formatted_results),
            "search_parameters": {
                "similarity_threshold": similarity_threshold,
                "max_results": max_results
            }
        }
    
    async def _get_server_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle server status request."""
        jama_status = self.jama_client.test_connection()
        
        status = {
            "server_name": "simple-jama-mcp-server",
            "initialized": self.is_initialized,
            "timestamp": datetime.now().isoformat(),
            "components": {
                "jama_client": {
                    "available": True,
                    "connection_status": jama_status
                },
                "nlp_processor": {
                    "spacy_loaded": self.nlp_processor.nlp is not None,
                    "sentence_transformer_loaded": self.nlp_processor.sentence_model is not None
                }
            },
            "database": {
                "total_requirements": len(self.db.requirements),
                "requirements_with_keywords": len(self.db.keywords),
                "requirements_with_embeddings": len(self.db.embeddings),
                "requirements_with_business_rules": len(self.db.business_rules)
            }
        }
        
        return status

    async def run(self):
        """Run the MCP server."""
        await self.initialize()
        # In a real implementation, this would start the MCP server protocol
        logger.info("MCP Server is ready to handle requests")


def main():
    """Main entry point."""
    # Configuration from environment variables
    jama_url = os.getenv("JAMA_URL", "https://your-jama-instance.com")
    username = os.getenv("JAMA_USERNAME", "")
    password = os.getenv("JAMA_PASSWORD", "")
    
    if not all([jama_url, username, password]):
        logger.error("Missing required environment variables: JAMA_URL, JAMA_USERNAME, JAMA_PASSWORD")
        return
    
    # Create and run server
    server = SimpleJamaMCPServer(jama_url, username, password)
    
    try:
        asyncio.run(server.run())
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")


if __name__ == "__main__":
    main()