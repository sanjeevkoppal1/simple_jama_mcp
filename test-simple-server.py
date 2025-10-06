#!/usr/bin/env python3
"""
Test suite for Simple JAMA MCP Server
Basic tests to validate functionality without requiring JAMA credentials.
"""

import asyncio
import pytest
from unittest.mock import Mock, patch, AsyncMock
from simple_jama_mcp_server import (
    SimpleJamaClient, NLPProcessor, RequirementDatabase,
    SimpleJamaMCPServer, JamaRequirement, SearchResult
)


class TestJamaRequirement:
    """Test JamaRequirement dataclass."""
    
    def test_requirement_creation(self):
        req = JamaRequirement(
            id="REQ-001",
            title="Test Requirement",
            description="This is a test requirement",
            item_type="Requirement",
            project_id="123",
            created_date="2024-01-01"
        )
        
        assert req.id == "REQ-001"
        assert req.title == "Test Requirement"
        assert req.tags == []  # Default empty list
    
    def test_requirement_with_tags(self):
        req = JamaRequirement(
            id="REQ-002",
            title="Test",
            description="Test",
            item_type="Requirement",
            project_id="123",
            created_date="2024-01-01",
            tags=["security", "authentication"]
        )
        
        assert req.tags == ["security", "authentication"]


class TestNLPProcessor:
    """Test NLP processor functionality."""
    
    @pytest.fixture
    def processor(self):
        return NLPProcessor()
    
    def test_extract_keywords_basic(self, processor):
        text = "The system shall authenticate users with valid credentials"
        keywords = processor.extract_keywords(text)
        
        assert isinstance(keywords, list)
        assert len(keywords) > 0
        # Should extract meaningful words
        assert any(word in keywords for word in ["system", "authenticate", "users", "credentials"])
    
    def test_extract_business_rules_conditional(self, processor):
        text = """
        If the user provides valid credentials, then the system must grant access.
        When a user exceeds 3 attempts, the account should be locked.
        The system shall validate permissions unless user is admin.
        """
        
        rules = processor.extract_business_rules(text)
        
        assert isinstance(rules, list)
        assert len(rules) > 0
        # Should find conditional statements
        assert any("if" in rule.lower() and "then" in rule.lower() for rule in rules)
    
    def test_extract_business_rules_modal_verbs(self, processor):
        text = """
        The system must authenticate all users.
        Users shall provide valid credentials.
        The application should validate input.
        Access is required for authorized users.
        """
        
        rules = processor.extract_business_rules(text)
        
        assert isinstance(rules, list)
        # Should find sentences with modal verbs
        modal_verbs = ["must", "shall", "should", "required"]
        found_modals = any(
            any(modal in rule.lower() for modal in modal_verbs)
            for rule in rules
        )
        assert found_modals
    
    def test_generate_embedding_without_model(self, processor):
        # Without sentence transformer model
        embedding = processor.generate_embedding("test text")
        assert embedding is None
    
    def test_calculate_similarity_none_embeddings(self, processor):
        similarity = processor.calculate_similarity(None, None)
        assert similarity == 0.0


class TestRequirementDatabase:
    """Test requirement database functionality."""
    
    @pytest.fixture
    def db(self):
        return RequirementDatabase()
    
    @pytest.fixture
    def sample_requirements(self):
        return [
            JamaRequirement(
                id="REQ-001",
                title="User Authentication",
                description="The system shall authenticate users using username and password",
                item_type="Requirement",
                project_id="123",
                created_date="2024-01-01",
                tags=["security", "authentication"]
            ),
            JamaRequirement(
                id="REQ-002",
                title="Data Validation",
                description="The system must validate all input data before processing",
                item_type="Requirement",
                project_id="123",
                created_date="2024-01-01",
                tags=["validation", "security"]
            ),
            JamaRequirement(
                id="REQ-003",
                title="Performance Requirements",
                description="The system should respond to user requests within 2 seconds",
                item_type="Requirement",
                project_id="123",
                created_date="2024-01-01",
                tags=["performance"]
            )
        ]
    
    def test_add_requirement(self, db, sample_requirements):
        req = sample_requirements[0]
        keywords = ["system", "authenticate", "users"]
        business_rules = ["The system shall authenticate users"]
        
        db.add_requirement(req, keywords=keywords, business_rules=business_rules)
        
        assert req.id in db.requirements
        assert db.requirements[req.id] == req
        assert db.keywords[req.id] == keywords
        assert db.business_rules[req.id] == business_rules
    
    def test_search_by_keywords(self, db, sample_requirements):
        # Add requirements to database
        for req in sample_requirements:
            keywords = req.description.lower().split()[:5]  # Simple keyword extraction
            db.add_requirement(req, keywords=keywords)
        
        # Search for authentication-related keywords
        results = db.search_by_keywords(["authenticate", "users"], limit=10)
        
        assert isinstance(results, list)
        assert len(results) > 0
        assert all(isinstance(result, SearchResult) for result in results)
        
        # Should find the authentication requirement
        auth_result = next((r for r in results if "authenticate" in r.requirement.description.lower()), None)
        assert auth_result is not None
        assert auth_result.match_type == "keyword"
    
    def test_search_business_rules(self, db, sample_requirements):
        # Add requirements with business rules
        for req in sample_requirements:
            business_rules = [req.description] if "shall" in req.description or "must" in req.description else []
            db.add_requirement(req, business_rules=business_rules)
        
        # Search for business rules
        results = db.search_business_rules("validate", limit=10)
        
        assert isinstance(results, list)
        # Should find validation-related business rules
        if results:  # May be empty if no business rules contain "validate"
            assert all(result.match_type == "business_rule" for result in results)


class TestSimpleJamaClient:
    """Test JAMA client functionality."""
    
    def test_client_initialization(self):
        client = SimpleJamaClient("https://test.com", "user", "pass")
        
        assert client.base_url == "https://test.com"
        assert client.auth.username == "user"
        assert client.auth.password == "pass"
    
    @patch('requests.Session.get')
    def test_test_connection_success(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        client = SimpleJamaClient("https://test.com", "user", "pass")
        result = client.test_connection()
        
        assert result["success"] is True
        assert "successful" in result["message"]
    
    @patch('requests.Session.get')
    def test_test_connection_failure(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 401
        mock_get.return_value = mock_response
        
        client = SimpleJamaClient("https://test.com", "user", "pass")
        result = client.test_connection()
        
        assert result["success"] is False
        assert "401" in result["message"]
    
    @patch('requests.Session.get')
    def test_get_requirements_success(self, mock_get):
        # Mock successful API response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {
                    "id": 1001,
                    "fields": {
                        "name": "Test Requirement",
                        "description": "This is a test requirement"
                    },
                    "itemType": {"display": "Requirement"},
                    "createdDate": "2024-01-01T00:00:00Z"
                }
            ]
        }
        mock_get.return_value = mock_response
        
        client = SimpleJamaClient("https://test.com", "user", "pass")
        requirements = client.get_requirements(123, max_results=10)
        
        assert len(requirements) == 1
        req = requirements[0]
        assert req.id == "1001"
        assert req.title == "Test Requirement"
        assert req.description == "This is a test requirement"
        assert req.project_id == "123"


class TestSimpleJamaMCPServer:
    """Test MCP server functionality."""
    
    @pytest.fixture
    def server(self):
        return SimpleJamaMCPServer("https://test.com", "user", "pass")
    
    @pytest.mark.asyncio
    async def test_server_initialization(self, server):
        # Mock the JAMA client test_connection
        with patch.object(server.jama_client, 'test_connection', return_value={"success": True}):
            with patch.object(server.nlp_processor, 'initialize', new_callable=AsyncMock):
                await server.initialize()
                assert server.is_initialized is True
    
    @pytest.mark.asyncio
    async def test_get_server_status(self, server):
        # Mock initialization
        server.is_initialized = True
        
        with patch.object(server.jama_client, 'test_connection', return_value={"success": True}):
            status = await server._get_server_status({})
            
            assert status["initialized"] is True
            assert "components" in status
            assert "database" in status
            assert status["components"]["jama_client"]["available"] is True
    
    @pytest.mark.asyncio
    async def test_search_requirements_no_data(self, server):
        server.is_initialized = True
        
        result = await server._search_requirements({
            "query": "test query",
            "project_id": 123,
            "search_type": "all"
        })
        
        assert "error" in result
        assert "No requirements loaded" in result["error"]
        assert "ingest_project" in result["suggestion"]
    
    @pytest.mark.asyncio
    async def test_analyze_requirement_not_found(self, server):
        server.is_initialized = True
        
        result = await server._analyze_requirement({
            "requirement_id": "NON-EXISTENT"
        })
        
        assert "error" in result
        assert "not found" in result["error"]


def run_tests():
    """Run all tests."""
    print("Running Simple JAMA MCP Server Tests")
    print("=" * 40)
    
    # Run pytest
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_tests()