#!/usr/bin/env python3
"""
Example usage of Simple JAMA MCP Server
Demonstrates various search and analysis capabilities.
"""

import asyncio
import json
import os
from simple_jama_mcp_server import SimpleJamaMCPServer


async def demonstrate_server():
    """Demonstrate server capabilities."""
    
    # Initialize server
    jama_url = os.getenv("JAMA_URL", "https://demo.jamacloud.com")
    username = os.getenv("JAMA_USERNAME", "demo")
    password = os.getenv("JAMA_PASSWORD", "demo")
    
    server = SimpleJamaMCPServer(jama_url, username, password)
    await server.initialize()
    
    # Example project ID (replace with actual project)
    project_id = 123
    
    print("🚀 Simple JAMA MCP Server Demo")
    print("=" * 50)
    
    # 1. Check server status
    print("\n1. Checking server status...")
    status = await server._get_server_status({})
    print(f"Server initialized: {status['initialized']}")
    print(f"JAMA connection: {status['components']['jama_client']['connection_status']['success']}")
    print(f"NLP models loaded: spaCy={status['components']['nlp_processor']['spacy_loaded']}, "
          f"Transformers={status['components']['nlp_processor']['sentence_transformer_loaded']}")
    
    # 2. Ingest project data
    print(f"\n2. Ingesting project {project_id}...")
    try:
        ingest_result = await server._ingest_project({
            "project_id": project_id,
            "max_requirements": 50
        })
        if "error" in ingest_result:
            print(f"❌ Ingestion failed: {ingest_result['error']}")
            print("Note: This is expected in demo mode without real JAMA credentials")
            return
        else:
            print(f"✅ Loaded {ingest_result['requirements_loaded']} requirements")
            print(f"   Processed {ingest_result['requirements_processed']} with NLP")
    except Exception as e:
        print(f"❌ Ingestion failed: {e}")
        print("Note: This is expected in demo mode without real JAMA credentials")
        return
    
    # 3. Search examples
    search_examples = [
        {
            "name": "Authentication Search",
            "query": "user authentication login security",
            "search_type": "all"
        },
        {
            "name": "Business Rules Search",
            "query": "if user access then validate permissions",
            "search_type": "business_rules"
        },
        {
            "name": "Semantic Search",
            "query": "system performance requirements",
            "search_type": "semantic",
            "similarity_threshold": 0.6
        },
        {
            "name": "Keyword Search",
            "query": "database connection timeout",
            "search_type": "keyword"
        }
    ]
    
    for i, example in enumerate(search_examples, 3):
        print(f"\n{i}. {example['name']}")
        print(f"   Query: '{example['query']}'")
        print(f"   Type: {example['search_type']}")
        
        search_args = {
            "query": example["query"],
            "project_id": project_id,
            "search_type": example["search_type"],
            "max_results": 5
        }
        
        if "similarity_threshold" in example:
            search_args["similarity_threshold"] = example["similarity_threshold"]
        
        try:
            result = await server._search_requirements(search_args)
            
            if "error" in result:
                print(f"   ❌ {result['error']}")
            else:
                print(f"   ✅ Found {result['total_found']} results")
                
                for j, req in enumerate(result['results'][:3], 1):
                    print(f"      {j}. {req['title']} (score: {req['relevance_score']})")
                    print(f"         Type: {req['match_type']}, ID: {req['requirement_id']}")
                    if req['matched_content']:
                        print(f"         Match: {req['matched_content']}")
        
        except Exception as e:
            print(f"   ❌ Search failed: {e}")
    
    # 4. Similarity search example
    print(f"\n{len(search_examples) + 3}. Finding Similar Requirements")
    similarity_text = ("The system shall authenticate users using multi-factor "
                      "authentication before granting access to sensitive data")
    print(f"   Reference: '{similarity_text[:60]}...'")
    
    try:
        similarity_result = await server._find_similar_requirements({
            "reference_text": similarity_text,
            "similarity_threshold": 0.5,
            "max_results": 3
        })
        
        if "error" in similarity_result:
            print(f"   ❌ {similarity_result['error']}")
        else:
            print(f"   ✅ Found {similarity_result['total_found']} similar requirements")
            for j, req in enumerate(similarity_result['results'], 1):
                print(f"      {j}. {req['title']} (similarity: {req['similarity_score']})")
                print(f"         ID: {req['requirement_id']}")
    
    except Exception as e:
        print(f"   ❌ Similarity search failed: {e}")
    
    # 5. Requirement analysis example
    print(f"\n{len(search_examples) + 4}. Analyzing Specific Requirement")
    
    # Try to analyze first available requirement
    if server.db.requirements:
        first_req_id = next(iter(server.db.requirements.keys()))
        print(f"   Analyzing requirement: {first_req_id}")
        
        try:
            analysis = await server._analyze_requirement({
                "requirement_id": first_req_id
            })
            
            print(f"   ✅ Analysis complete")
            print(f"      Title: {analysis['title']}")
            print(f"      Type: {analysis['item_type']}")
            print(f"      Keywords: {len(analysis['nlp_analysis']['keywords'])}")
            print(f"      Business Rules: {analysis['nlp_analysis']['business_rule_count']}")
            print(f"      Text Length: {analysis['nlp_analysis']['text_length']} chars")
            
            if analysis['nlp_analysis']['keywords']:
                print(f"      Top Keywords: {', '.join(analysis['nlp_analysis']['keywords'][:5])}")
            
            if analysis['nlp_analysis']['business_rules']:
                print(f"      Business Rules:")
                for rule in analysis['nlp_analysis']['business_rules'][:2]:
                    print(f"        - {rule[:80]}...")
        
        except Exception as e:
            print(f"   ❌ Analysis failed: {e}")
    else:
        print(f"   ❌ No requirements available for analysis")
    
    print("\n" + "=" * 50)
    print("🎉 Demo complete!")
    print("\nTo use with real data:")
    print("1. Set proper JAMA_URL, JAMA_USERNAME, JAMA_PASSWORD")
    print("2. Use a valid project_id")
    print("3. Run ingest_project first to load data")


def demonstrate_nlp_features():
    """Demonstrate standalone NLP features."""
    from simple_jama_mcp_server import NLPProcessor
    
    print("\n🧠 NLP Features Demo")
    print("=" * 30)
    
    # Create processor (without full initialization for demo)
    processor = NLPProcessor()
    
    # Example requirement text
    sample_text = """
    The system shall authenticate users using multi-factor authentication.
    If the user provides valid credentials, then the system must grant access.
    When a user exceeds 3 failed login attempts, the account should be locked.
    The application must validate user permissions before allowing data access.
    Performance requirements specify that login should complete within 2 seconds.
    """
    
    print(f"Sample Text: {sample_text.strip()}")
    
    # 1. Keyword extraction (works without spaCy)
    print(f"\n1. Keyword Extraction:")
    keywords = processor.extract_keywords(sample_text)
    print(f"   Keywords: {', '.join(keywords[:10])}")
    
    # 2. Business rule extraction
    print(f"\n2. Business Rule Extraction:")
    rules = processor.extract_business_rules(sample_text)
    print(f"   Found {len(rules)} business rules:")
    for i, rule in enumerate(rules, 1):
        print(f"   {i}. {rule}")
    
    # 3. Note about embeddings
    print(f"\n3. Embeddings:")
    print(f"   Sentence transformer model required for semantic search")
    print(f"   Install: pip install sentence-transformers")


async def main():
    """Main demo function."""
    print("Simple JAMA MCP Server - Example Usage")
    print("======================================")
    
    # Check if we have credentials
    has_credentials = all([
        os.getenv("JAMA_URL"),
        os.getenv("JAMA_USERNAME"),
        os.getenv("JAMA_PASSWORD")
    ])
    
    if has_credentials:
        print("✅ Credentials found - running full demo")
        await demonstrate_server()
    else:
        print("⚠️  No credentials found - running NLP features demo only")
        print("Set JAMA_URL, JAMA_USERNAME, JAMA_PASSWORD for full demo")
        demonstrate_nlp_features()


if __name__ == "__main__":
    asyncio.run(main())