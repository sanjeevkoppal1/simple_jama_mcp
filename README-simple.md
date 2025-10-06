# Simple JAMA MCP Server

A focused Model Context Protocol (MCP) server for JAMA Connect that provides intelligent requirement searching using Natural Language Processing.

## 🎯 Key Features

- **Semantic Search**: Find requirements using natural language queries with vector similarity
- **Business Rule Extraction**: Automatically identify and search business rules within requirements
- **Keyword Analysis**: Extract and match important keywords from requirement text
- **Multi-modal Search**: Combine semantic, keyword, and business rule search strategies
- **Real-time Processing**: Process and analyze requirements on-demand
- **Simple Architecture**: Lightweight, focused implementation for easy deployment

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- JAMA Connect instance with API access
- Basic understanding of MCP (Model Context Protocol)

### Installation

1. **Install dependencies:**
```bash
pip install -r requirements-simple.txt
```

2. **Download spaCy model:**
```bash
python -m spacy download en_core_web_sm
```

3. **Set environment variables:**
```bash
export JAMA_URL="https://your-jama-instance.com"
export JAMA_USERNAME="your-username"
export JAMA_PASSWORD="your-password"
```

4. **Run the server:**
```bash
python simple-jama-mcp-server.py
```

## 🔧 Configuration

Configure the server using environment variables:

- `JAMA_URL`: Your JAMA Connect instance URL
- `JAMA_USERNAME`: JAMA username for API access
- `JAMA_PASSWORD`: JAMA password for API access

## 📡 Available Tools

### 1. Search Requirements
Search JAMA requirements using natural language queries.

**Parameters:**
- `query` (required): Natural language search query
- `project_id` (required): JAMA project ID to search
- `search_type`: Type of search ("semantic", "keyword", "business_rules", "all")
- `similarity_threshold`: Minimum similarity threshold (0.0-1.0)
- `max_results`: Maximum number of results (1-50)

**Example:**
```json
{
    "query": "user authentication requirements",
    "project_id": 123,
    "search_type": "all",
    "similarity_threshold": 0.7,
    "max_results": 10
}
```

### 2. Ingest Project
Load and process requirements from a JAMA project.

**Parameters:**
- `project_id` (required): JAMA project ID to ingest
- `max_requirements`: Maximum number of requirements to process (1-1000)

### 3. Analyze Requirement
Perform detailed NLP analysis on a specific requirement.

**Parameters:**
- `requirement_id` (required): JAMA requirement ID to analyze

### 4. Find Similar Requirements
Find requirements similar to a given text.

**Parameters:**
- `reference_text` (required): Reference text to find similar requirements
- `similarity_threshold`: Minimum similarity threshold (0.0-1.0)
- `max_results`: Maximum number of results (1-50)

### 5. Get Server Status
Get current server status and statistics.

## 🧠 NLP Capabilities

### Semantic Search
- Uses sentence transformers (all-MiniLM-L6-v2) for vector embeddings
- Cosine similarity matching for semantic relevance
- Configurable similarity thresholds

### Business Rule Extraction
Automatically identifies business rules using patterns:
- "if ... then ..." statements
- "when ... must ..." conditions
- "shall ... if ..." requirements
- Modal verbs indicating rules (must, shall, should, required, mandatory)

### Keyword Extraction
- Named entity recognition (organizations, persons, products)
- Important nouns and adjectives extraction
- Stop word filtering and lemmatization

## 🏗️ Architecture

### Core Components

1. **SimpleJamaClient**: Lightweight JAMA Connect API client
2. **NLPProcessor**: Natural language processing engine
3. **RequirementDatabase**: In-memory requirement storage and indexing
4. **SimpleJamaMCPServer**: Main MCP server implementation

### Data Flow

1. Requirements fetched from JAMA Connect API
2. NLP processing extracts keywords, business rules, and embeddings
3. Processed data stored in in-memory database with indexes
4. Search queries use multiple strategies for comprehensive results

## 🔍 Search Strategies

### 1. Keyword Search
- Extracts keywords from query and requirements
- Calculates overlap scores
- Finds exact and partial keyword matches

### 2. Semantic Search
- Generates vector embeddings for queries and requirements
- Uses cosine similarity for semantic matching
- Finds conceptually similar content even without keyword overlap

### 3. Business Rule Search
- Searches within extracted business rules
- Finds rule-specific content and conditions
- Highlights matched business rule text

### 4. Combined Search
- Merges results from all search strategies
- Removes duplicates and ranks by relevance
- Provides comprehensive search coverage

## 🚀 Usage Examples

### Basic Requirement Search
```python
# Search for authentication-related requirements
result = await server.search_requirements({
    "query": "user login authentication security",
    "project_id": 123,
    "search_type": "all"
})
```

### Business Rule Search
```python
# Find business rules about access control
result = await server.search_requirements({
    "query": "if user role admin then access granted",
    "project_id": 123,
    "search_type": "business_rules"
})
```

### Semantic Similarity
```python
# Find similar requirements to a specification
result = await server.find_similar_requirements({
    "reference_text": "The system shall validate user credentials before granting access",
    "similarity_threshold": 0.8
})
```

## 🔧 Customization

### Adding Custom Business Rule Patterns
```python
# In NLPProcessor.__init__()
self.business_rule_patterns.extend([
    r"unless\s+(.+?)\s+the\s+system\s+(.+)",
    r"provided\s+that\s+(.+?)\s+then\s+(.+)"
])
```

### Custom Keyword Extraction
```python
# Override extract_keywords method for domain-specific extraction
def extract_keywords(self, text: str) -> List[str]:
    # Add custom financial domain keywords
    financial_terms = ["mortgage", "loan", "credit", "payment"]
    # ... custom implementation
```

## 🐛 Troubleshooting

### Common Issues

1. **spaCy model not found**
   ```bash
   python -m spacy download en_core_web_sm
   ```

2. **JAMA connection failed**
   - Verify JAMA_URL, JAMA_USERNAME, JAMA_PASSWORD
   - Check network connectivity and API permissions

3. **No search results**
   - Ensure project data is ingested first using `ingest_project`
   - Check similarity thresholds are not too high

4. **Memory issues with large projects**
   - Reduce `max_requirements` in ingest_project
   - Process projects in batches

## 📈 Performance Tips

- **Batch Processing**: Ingest requirements in batches for large projects
- **Similarity Thresholds**: Adjust thresholds based on search precision needs
- **Model Selection**: Consider different sentence transformer models for domain-specific use cases
- **Caching**: Results are cached in memory during server session

## 🔐 Security Notes

- Store credentials securely using environment variables
- Use HTTPS for JAMA Connect connections
- Implement proper authentication and authorization
- Regularly update dependencies for security patches

## 📄 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review existing GitHub issues
3. Create a new issue with detailed information